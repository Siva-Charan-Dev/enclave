"""The border between a client and the control plane: what goes up, what comes down, and what happens when either side misbehaves."""

import asyncio
import base64
import json
import logging

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fakes import FakeModel, call
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient

from enclave import contract
from enclave.contract import Line, Rejected, Report, SiteConfig, SyncRequest, sign, verify
from enclave.control.api import create_app as create_control
from enclave.embed import HashEmbedder, Lazy
from enclave.node.api import create_app as create_site
from enclave.node.store import SLOT, Outcome, Store
from enclave.node.uplink import Uplink
from enclave.search import Search

ADMIN = {"Authorization": "Bearer admin-token-for-tests"}


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        return self.now


async def fine():
    pass


class World:
    """A control plane and one site, joined by a wire that records every byte and can be cut."""

    def __init__(self, config, database):
        self.clock, self.key, self.config = Clock(), Ed25519PrivateKey.generate(), config
        self.control = create_control(database(), self.key, "admin-token-for-tests", self.clock)
        self.admin = TestClient(self.control, headers=ADMIN)
        self.store, self.sent, self.cut, self.change = Store(database(), self.clock), [], None, lambda r: r
        self.link = Uplink(self.store, {"model_server": fine, "search": fine}, httpx.MockTransport(self.wire))
        assert self.admin.post("/admin/tenants", json={"id": "acme", "name": "Acme"}).status_code == 201
        r = self.admin.post("/admin/sites", json={"id": "acme-berlin", "tenant": "acme", "config": config.model_dump()})
        self.token = r.json()["enrollment_token"]

    async def wire(self, request):
        self.sent.append(request)
        if self.cut == "before":
            raise httpx.ConnectError("no network")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(self.control), base_url="https://control") as c:
            r = await c.request(
                request.method,
                request.url.path,
                content=request.content,
                headers={k: v for k, v in request.headers.items() if k in ("authorization", "content-type")},
            )
        if self.cut == "after":
            raise httpx.ReadError("cut while answering")
        return self.change(httpx.Response(r.status_code, content=r.content, headers={"content-type": "application/json"}))

    def enroll(self):
        return asyncio.run(self.link.enroll("https://control", self.token))

    def sync(self):
        asyncio.run(self.link.sync())

    def use(self, n=1, **kw):
        for _ in range(n):
            self.store.count("hr", Outcome("small", "agent", 10, 5, **kw))

    def fleet(self):
        return self.admin.get("/admin/fleet").json()["sites"][0]


@pytest.fixture
def world(config, database):
    return World(config, database)


def test_enroll_sync_and_fleet_view(world):
    assert world.fleet()["status"] == "never seen"
    assert world.enroll() == "acme-berlin"
    world.use(3, refused=True)
    world.use(1, failure="model_timeout")
    world.clock.now += SLOT + 60
    world.sync()
    s = world.fleet()
    assert s["status"] == "ok" and s["config"] == {"wanted": 1, "running": 0} and world.store.config().version == 1
    assert (
        s["use"]["requests"] == 4
        and s["use"]["refused"] == 3
        and s["use"]["failures"] == {"model_timeout": 1}
        and s["use"]["p95_seconds_at_most"] == 1
    )
    world.sync()
    assert world.fleet()["config"] == {"wanted": 1, "running": 1} and world.fleet()["use"]["requests"] == 4
    world.clock.now += 3600
    assert world.fleet()["status"] == "silent"


def test_new_settings_arrive_and_operators_cannot_overwrite_each_other(world, config):
    world.enroll()
    world.sync()
    new = config.model_copy(update={"version": 1, "engine": "langgraph"}).model_dump()
    assert world.admin.put("/admin/sites/acme-berlin/config", json=new).json()["version"] == 2
    assert world.admin.put("/admin/sites/acme-berlin/config", json=new).status_code == 409
    world.sync()
    assert world.store.config().engine == "langgraph" and world.store.config().version == 2


@pytest.mark.parametrize("cut", ["before", "after"])
def test_a_broken_connection_loses_and_doubles_nothing(world, cut):
    world.enroll()
    world.use(5)
    world.clock.now += SLOT + 60
    world.cut = cut
    for _ in range(3):
        with pytest.raises(httpx.HTTPError):
            world.sync()
    world.use(2)
    world.clock.now += SLOT + 60
    world.cut = None
    world.sync()
    world.sync()
    assert world.fleet()["use"]["requests"] == 7 and world.store.waiting() == []


def test_the_token_works_once_for_a_day(world):
    world.enroll()
    with pytest.raises(httpx.HTTPStatusError):
        world.enroll()
    old = world.store.get("control")["credential"]
    world.token = world.admin.post("/admin/sites/acme-berlin/token").json()["enrollment_token"]
    with pytest.raises(httpx.HTTPStatusError):  # the old credential is dead at once
        world.sync()
    world.clock.now += 86401
    with pytest.raises(httpx.HTTPStatusError):
        world.enroll()
    assert world.store.get("control")["credential"] == old


def test_somebody_posing_as_the_control_plane(world):
    fake = base64.b64encode(Ed25519PrivateKey.generate().public_key().public_bytes_raw()).decode()
    world.change = lambda r: httpx.Response(200, json=r.json() | {"public_key": fake})
    with pytest.raises(Rejected):
        world.enroll()
    assert world.store.get("control") is None
    with pytest.raises(ValueError, match="https"):
        asyncio.run(world.link.enroll("http://control", world.token))


def test_settings_are_refused_when_forged_old_or_for_another_site(config):
    key = Ed25519PrivateKey.generate()
    public = base64.b64encode(key.public_key().public_bytes_raw()).decode()
    new = config.model_copy(update={"version": 5})
    good = sign(key, "a", new)
    assert verify(public, "a", 4, good) == new
    raw = base64.b64encode(base64.b64decode(good.payload).replace(b"hybrid", b"dense ")).decode()
    for site, current, signed in (
        ("b", 4, good),
        ("a", 5, good),
        ("a", 6, good),
        ("a", 4, sign(Ed25519PrivateKey.generate(), "a", new)),
        ("a", 4, good.model_copy(update={"payload": raw})),
        ("a", 4, good.model_copy(update={"signature": "%%"})),
    ):
        with pytest.raises(Rejected):
            verify(public, site, current, signed)


def test_a_forged_answer_changes_nothing_at_the_site(world, config):
    world.enroll()
    world.change = lambda r: httpx.Response(
        200,
        json=r.json()
        | {"config": sign(Ed25519PrivateKey.generate(), "acme-berlin", config.model_copy(update={"version": 9})).model_dump()},
    )
    with pytest.raises(Rejected):
        world.sync()
    assert world.store.config() is None


def test_nothing_a_client_types_leaves_the_site(world, config, caplog):
    """Puts a marker into everything a client can type, provokes failures too, and looks for the markers in every byte sent."""
    caplog.set_level(logging.DEBUG)
    marks = {
        k: f"zq{k}zq" for k in ("workspace", "label", "docid", "title", "text", "question", "answer", "query", "tool", "model", "system")
    }
    world.enroll()
    search = Search(QdrantClient(":memory:"), Lazy(HashEmbedder))
    model = FakeModel([call(query=marks["query"])], marks["answer"], [call(marks["tool"], x=marks["query"])], 500, marks["answer"])
    http = TestClient(create_site(world.store, search, model.server(), config))
    head = {"Authorization": f"Bearer {world.store.create_key(marks['workspace'], marks['label'])}"}
    assert (
        http.put(f"/v1/documents/{marks['docid']}", json={"title": marks["title"], "text": marks["text"]}, headers=head).status_code == 200
    )
    messages = [{"role": "system", "content": marks["system"]}, {"role": "user", "content": marks["question"]}]
    tool = {"type": "function", "function": {"name": marks["tool"]}}
    codes = [
        http.post("/v1/chat/completions", json=b, headers=head).status_code
        for b in (
            {"model": "agent", "messages": messages},
            {"model": "agent", "messages": messages, "tools": [tool]},
            {"model": "small", "messages": messages},
            {"model": marks["model"], "messages": messages},
            {"model": "small", "messages": messages, "stream": True},
        )
    ]
    assert codes == [200, 200, 502, 404, 200]

    def broken(*a, **k):
        raise RuntimeError(marks["text"])

    search.find = broken
    assert http.post("/v1/chat/completions", json={"model": "agent", "messages": messages}, headers=head).status_code == 503

    async def down():
        raise RuntimeError(marks["text"])

    world.link.checks["search"] = down
    world.clock.now += SLOT + 60
    world.sync()
    body = json.loads(world.sent[-1].content)
    assert body["search"] == "down" and sum(x["requests"] for r in body["reports"] for x in r["lines"]) == 5
    wire = "".join(f"{r.method} {r.url} {dict(r.headers)} {r.content.decode()}" for r in world.sent)
    assert [m for m in marks.values() if m in wire] == []
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("enclave"))
    assert [m for m in marks.values() if m in ours] == []  # and our own log stays clean


def test_no_field_going_up_can_hold_free_text():
    """Fails when someone adds an open text field to what a site sends."""

    def strings(schema, defs, path=""):
        if "$ref" in schema:
            schema = defs[schema["$ref"].split("/")[-1]]
        if schema.get("type") == "string" and not ("pattern" in schema or "enum" in schema or "const" in schema):
            yield path
        for k, v in schema.get("properties", {}).items():
            yield from strings(v, defs, f"{path}.{k}")
        for k in ("items", "propertyNames", "additionalProperties"):
            if isinstance(schema.get(k), dict):
                yield from strings(schema[k], defs, f"{path}[{k}]")
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is not True and ("additionalProperties" in schema), path

    schema = SyncRequest.model_json_schema()
    assert list(strings(schema, schema["$defs"])) == []
    assert all(
        m.model_config["extra"] == "forbid"
        for m in vars(contract).values()
        if isinstance(m, type) and issubclass(m, BaseModel) and m.__module__ == contract.__name__
    )


def test_the_ledger_holds_every_byte_that_left(world):
    world.enroll()
    world.use(2)
    world.clock.now += SLOT + 60
    world.cut = "before"
    with pytest.raises(httpx.HTTPError):
        world.sync()
    world.cut = None
    world.sync()
    world.sync()
    kept = [r["body"] for r in world.store.read_ledger()]
    assert kept[1:] == [r.content.decode() for r in world.sent[1:]] and len(kept) == 4  # failed attempts too
    assert world.token not in kept[0] and world.store.check_ledger() == 4


@pytest.mark.parametrize(
    "harm", ["UPDATE ledger SET body='{}' WHERE n=2", "DELETE FROM ledger WHERE n=2", "UPDATE ledger SET at=1 WHERE n=2"]
)
def test_a_changed_ledger_is_found(world, harm):
    world.enroll()
    world.sync(), world.sync()
    with world.store.db.begin() as c:
        c.exec_driver_sql(harm)
    with pytest.raises(ValueError, match="entry 2"):
        world.store.check_ledger()


def test_a_ledger_that_was_cut_or_rewritten_is_found_with_the_hash_of_the_control_plane(world):
    world.enroll()
    world.sync(), world.sync(), world.sync()
    noted = world.fleet()["ledger"]
    assert world.store.check_ledger(noted) == 4
    with world.store.db.begin() as c:
        c.exec_driver_sql("DELETE FROM ledger WHERE n>2")
    assert world.store.check_ledger() == 2  # alone, a shorter ledger looks fine
    with pytest.raises(ValueError, match="does not contain"):
        world.store.check_ledger(noted)


def test_nothing_is_sent_that_cannot_be_recorded(world):
    world.enroll()
    before = len(world.sent)

    def full(body):
        raise OSError("disk full")

    world.store.record = full
    with pytest.raises(OSError):
        world.sync()
    assert len(world.sent) == before


def test_the_control_plane_refuses_unknown_fields(world):
    world.enroll()
    body = json.loads(asyncio.run(world.link.build()).model_dump_json())
    head = {"Authorization": f"Bearer {world.store.get('control')['credential']}"}
    c = TestClient(world.control)
    assert c.post("/v1/sync", json=body, headers=head).status_code == 200
    assert c.post("/v1/sync", json=body | {"note": "hello"}, headers=head).status_code == 422
    assert c.post("/v1/sync", json=body | {"software": "a sentence"}, headers=head).status_code == 422
    with pytest.raises(ValidationError):
        Line(model="a sentence with spaces", kind="chat", seconds=[0] * 7)


def test_one_client_cannot_act_for_another(world, config):
    world.enroll()
    world.admin.post("/admin/tenants", json={"id": "bolt", "name": "Bolt"})
    world.admin.post("/admin/sites", json={"id": "bolt-one", "tenant": "bolt", "config": config.model_dump()})
    world.use()
    world.clock.now += SLOT + 60
    world.sync()
    use = {s["site"]: s["use"]["requests"] for s in world.admin.get("/admin/fleet").json()["sites"]}
    assert use == {"acme-berlin": 1, "bolt-one": 0}


@pytest.mark.parametrize("path", ["/admin/fleet", "/v1/sync"])
def test_strangers_are_turned_away(world, path):
    c = TestClient(world.control)
    for head in ({}, {"Authorization": "Bearer "}, {"Authorization": "Bearer None"}):
        assert c.request("GET" if "admin" in path else "POST", path, headers=head, json={}).status_code == 401


def test_a_site_works_without_the_control_plane(world):
    world.enroll()
    world.sync()
    world.cut = "before"
    world.use()
    with pytest.raises(httpx.HTTPError):
        world.sync()
    assert world.store.config().version == 1


def test_the_uplink_waits_until_the_site_is_enrolled(world):
    async def go():
        running = asyncio.create_task(world.link.forever(0.01))
        await asyncio.sleep(0.1)
        assert not running.done() and world.sent == []
        await world.link.enroll("https://control", world.token)
        for _ in range(200):
            await asyncio.sleep(0.02)
            if world.store.config():
                break
        running.cancel()

    asyncio.run(go())
    assert world.store.config().version == 1


def test_a_very_late_line_is_not_counted_twice(world):
    world.use()
    world.clock.now += SLOT + 60
    world.store.close_slots()
    world.store.close_slots()
    assert [r.number for r in world.store.waiting()] == [1] and isinstance(world.store.waiting()[0], Report)


def test_settings_have_to_make_sense():
    with pytest.raises(ValidationError):
        SiteConfig(models=["a"], default_model="b")

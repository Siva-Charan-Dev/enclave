"""MCP, shared limits and traces."""

import asyncio
import json
import os

import fakeredis
import httpx2
import pytest
import redis.asyncio
from fakes import FakeModel, call
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from qdrant_client import QdrantClient

from enclave.embed import HashEmbedder, Lazy
from enclave.node import limits
from enclave.node.api import create_app
from enclave.node.limits import SharedSlots, Slots
from enclave.node.store import Store
from enclave.search import Search

ASK = {"model": "agent", "messages": [{"role": "user", "content": "How many days of leave?"}]}


class Site:
    def __init__(self, config, url, *turns, **parts):
        self.store, self.model = Store(url), FakeModel(*(turns or ["28 days [1]"]))
        self.search = Search(QdrantClient(":memory:"), Lazy(HashEmbedder))
        self.start = lambda: create_app(self.store, self.search, self.model.server(), config, **parts)
        self.http, self.key = TestClient(self.start()), self.store.create_key("hr", groups=["board"])
        self.put("leave", "Every employee gets 28 days of leave.")

    def head(self, key=None):
        return {"Authorization": f"Bearer {key or self.key}"}

    def put(self, id, text, groups=()):
        body = {"title": id.title(), "text": text, "groups": list(groups)}
        assert self.http.put(f"/v1/documents/{id}", json=body, headers=self.head()).status_code == 200

    def ask(self, **change):
        return self.http.post("/v1/chat/completions", json=ASK | change, headers=self.head())


# MCP, with the official client


def mcp(site, key, use):
    async def go():
        app = site.start()
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app), headers=site.head(key)) as http,
            streamable_http_client("http://site.internal/mcp/", http_client=http) as (read, write, *_),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            return await use(session)

    return asyncio.run(go())


def test_mcp_offers_search_within_the_rights_of_the_key(config, database):
    s = Site(config, database())
    s.put("salary", "The director earns 123456 euros.", ["board"])

    async def use(session):
        names = sorted(t.name for t in (await session.list_tools()).tools)
        found = await session.call_tool("search_documents", {"query": "what does the director earn"})
        listed = await session.call_tool("list_documents", {})
        return names, found.content[0].text, listed.content[0].text

    names, found, listed = mcp(s, s.key, use)
    assert names == ["list_documents", "search_documents"] and "[salary] Salary\nThe director earns 123456" in found and "salary" in listed
    _, found, listed = mcp(s, s.store.create_key("hr"), use)
    assert "123456" not in found and "28 days" in found and listed == "leave: Leave"
    assert mcp(s, s.store.create_key("legal"), use)[1:] == ("No passages found.", "There are no documents.")


def test_mcp_needs_a_key(config, database):
    s = Site(config, database())
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    for head in ({}, {"Authorization": "Bearer enc_wrong"}):
        assert s.http.post("/mcp/", json=body, headers=head).status_code == 401


# Limits


@pytest.fixture
def servers():
    """Two servers that share a Redis: a real one if TEST_REDIS is set, as on GitHub."""
    url, fake, name = os.environ.get("TEST_REDIS"), fakeredis.FakeServer(), f"test:{os.urandom(4).hex()}"
    return lambda: SharedSlots(redis.asyncio.from_url(url) if url else fakeredis.FakeAsyncRedis(server=fake), name)


def test_two_servers_share_one_limit(servers):
    async def go():
        a, b = servers(), servers()
        got = await asyncio.gather(*((a if i % 2 else b).take(5) for i in range(40)))
        slots = [s for s in got if s]
        assert len(slots) == 5 and await a.take(5) is None and await b.take(6)
        await b.give_back(slots[0]), await a.give_back(slots[1])  # it does not matter which server gives it back
        assert await b.take(5) and await b.take(5) is None
        await a.close(), await b.close()

    asyncio.run(go())


def test_slots_of_a_dead_server_come_back(servers, monkeypatch):
    async def go():
        monkeypatch.setattr(limits, "LEASE", 1)
        a = servers()
        assert await a.take(1) and await a.take(1) is None
        await asyncio.sleep(2.1)
        assert await a.take(1)
        await a.close()

    asyncio.run(go())


def test_without_redis_each_server_counts_for_itself():
    async def go():
        s = limits.connect("redis://127.0.0.1:9")
        slot = await s.take(1)
        assert slot and await s.take(1) is None
        await s.give_back(slot)
        assert await s.take(1)

    asyncio.run(go())


@pytest.mark.parametrize("turns, stream", [(["28 days [1]"], False), (["28 days [1]"], True), ([500], False), ([500], True)])
def test_every_request_gives_its_slot_back(config, database, turns, stream):
    slots = Slots()
    s = Site(config.model_copy(update={"max_parallel": 1}), database(), *turns, slots=slots)
    for _ in range(3):
        assert s.ask(stream=stream).status_code == (502 if turns == [500] else 200)
    assert not slots._mine
    slots._mine.add("somebody else")
    assert s.ask().status_code == 429


# Traces


@pytest.fixture
def traces():
    provider, kept = TracerProvider(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(kept))
    return provider.get_tracer("test"), kept


@pytest.mark.parametrize("engine", ["loop", "langgraph"])
def test_a_trace_shows_each_step(config, database, traces, engine):
    tracer, kept = traces
    s = Site(config.model_copy(update={"engine": engine}), database(), [call(query="leave")], "28 days [1]", tracer=tracer)
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    assert s.http.post("/v1/chat/completions", json=ASK, headers=s.head() | {"traceparent": parent}).status_code == 200
    spans = sorted(kept.get_finished_spans(), key=lambda x: x.start_time)
    assert [x.name for x in spans] == ["invoke_agent small", "search", "chat small", "search", "chat small"]
    root = spans[0]
    assert format(root.context.trace_id, "032x") == parent.split("-")[1] and all(
        x.parent.span_id == root.context.span_id for x in spans[1:]
    )
    assert root.attributes["gen_ai.usage.input_tokens"] == 20 and spans[1].attributes["enclave.search.results"] == 1


def test_a_failure_is_marked(config, database, traces):
    tracer, kept = traces
    Site(config, database(), 500, tracer=tracer).ask()
    spans = {x.name: x for x in kept.get_finished_spans()}
    assert all(spans[n].attributes["error.type"] == "model_failed" for n in ("chat small", "invoke_agent small"))


def test_traces_hold_no_text(config, database, traces):
    tracer, kept = traces
    s = Site(config, database(), [call(query="zqueryz")], "zanswerz [1]", 500, tracer=tracer)
    s.put("zidz", "ztextz leave")
    messages = [{"role": "user", "content": "zquestionz leave"}]
    s.ask(messages=messages), s.ask(messages=messages)

    def broken(*a, **k):
        raise RuntimeError("ztextz")

    s.search.find = broken
    assert s.ask(messages=messages).status_code == 503
    everything = " ".join(json.dumps(json.loads(x.to_json())) for x in kept.get_finished_spans())
    assert "search_failed" in everything
    assert [w for w in ("zqueryz", "zanswerz", "zidz", "ztextz", "zquestionz") if w in everything] == []

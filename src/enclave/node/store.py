"""What a site remembers: keys, the list of documents, use, and its settings. All of it stays at the client."""

import json
import secrets
import time
from dataclasses import dataclass, field

import sqlalchemy as sa

from ..contract import BUCKETS, Line, Report, SiteConfig, digest
from ..database import connect, insert

SLOT = 300  # seconds per line of use
T = sa.MetaData()
COUNTS = ["requests", "prompt_tokens", "completion_tokens", "refused", "invented_citations", *(f"s{i}" for i in range(len(BUCKETS) + 1))]
keys = sa.Table(
    "keys",
    T,
    sa.Column("hash", sa.String(64), primary_key=True),
    sa.Column("workspace", sa.String(63), nullable=False),
    sa.Column("label", sa.String(100)),
    sa.Column("created", sa.BigInteger),
    sa.Column("revoked", sa.BigInteger),
)
documents = sa.Table(
    "documents",
    T,
    sa.Column("workspace", sa.String(63), primary_key=True),
    sa.Column("id", sa.String(100), primary_key=True),
    sa.Column("title", sa.Text),
    sa.Column("sha256", sa.String(64)),
    sa.Column("passages", sa.Integer),
    sa.Column("updated", sa.BigInteger),
)
usage = sa.Table(
    "usage",
    T,
    sa.Column("start", sa.BigInteger, primary_key=True),
    sa.Column("model", sa.String(100), primary_key=True),
    sa.Column("kind", sa.String(10), primary_key=True),
    *(sa.Column(c, sa.BigInteger, nullable=False, default=0) for c in COUNTS),
)
failures = sa.Table(
    "failures",
    T,
    sa.Column("start", sa.BigInteger, primary_key=True),
    sa.Column("model", sa.String(100), primary_key=True),
    sa.Column("kind", sa.String(10), primary_key=True),
    sa.Column("code", sa.String(30), primary_key=True),
    sa.Column("n", sa.BigInteger, nullable=False),
)
spent = sa.Table(
    "spent",
    T,
    sa.Column("day", sa.BigInteger, primary_key=True),
    sa.Column("workspace", sa.String(63), primary_key=True),
    sa.Column("tokens", sa.BigInteger, nullable=False),
)
reports = sa.Table(
    "reports",
    T,
    sa.Column("number", sa.Integer, primary_key=True),
    sa.Column("start", sa.BigInteger, unique=True),
    sa.Column("body", sa.Text, nullable=False),
    sa.Column("stored", sa.Boolean, nullable=False, default=False),
)
facts = sa.Table("facts", T, sa.Column("name", sa.String(50), primary_key=True), sa.Column("value", sa.Text, nullable=False))


@dataclass
class Outcome:
    """What is counted about one request. There is no place for its text."""

    model: str
    kind: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    refused: bool = False
    invented_citations: int = 0
    failure: str | None = None
    began: float = field(default_factory=time.monotonic)


class Store:
    def __init__(self, url: str = "sqlite://", clock=time.time):
        self.db, self.clock = connect(url, T), clock

    # keys

    def create_key(self, workspace: str, label: str = "") -> str:
        """The key itself is shown once and never stored."""
        key = "enc_" + secrets.token_urlsafe(32)
        with self.db.begin() as c:
            c.execute(keys.insert().values(hash=digest(key), workspace=workspace, label=label[:100], created=int(self.clock())))
        return key

    def workspace_of(self, key: str) -> str | None:
        with self.db.connect() as c:
            return c.scalar(sa.select(keys.c.workspace).where(keys.c.hash == digest(key), keys.c.revoked.is_(None)))

    def list_keys(self) -> list[dict]:
        with self.db.connect() as c:
            return [{**r, "hash": r["hash"][:12]} for r in c.execute(sa.select(keys).order_by(keys.c.created)).mappings()]

    def revoke_key(self, start_of_hash: str) -> int:
        if len(start_of_hash) < 12 or not start_of_hash.isalnum():
            raise ValueError("give the 12 characters that the list shows")
        with self.db.begin() as c:
            return c.execute(
                keys.update().where(keys.c.hash.startswith(start_of_hash), keys.c.revoked.is_(None)).values(revoked=int(self.clock()))
            ).rowcount

    # documents

    def document(self, workspace: str, id: str) -> dict | None:
        with self.db.connect() as c:
            r = c.execute(sa.select(documents).where(documents.c.workspace == workspace, documents.c.id == id)).mappings().first()
            return dict(r) if r else None

    def documents(self, workspace: str) -> list[dict]:
        with self.db.connect() as c:
            return [
                dict(r)
                for r in c.execute(sa.select(documents).where(documents.c.workspace == workspace).order_by(documents.c.id)).mappings()
            ]

    def save_document(self, workspace: str, id: str, title: str, sha256: str, passages: int) -> None:
        values = {"title": title, "sha256": sha256, "passages": passages, "updated": int(self.clock())}
        with self.db.begin() as c:
            c.execute(
                insert(self.db, documents)
                .values(workspace=workspace, id=id, **values)
                .on_conflict_do_update(index_elements=["workspace", "id"], set_=values)
            )

    def forget_document(self, workspace: str, id: str) -> bool:
        with self.db.begin() as c:
            return c.execute(documents.delete().where(documents.c.workspace == workspace, documents.c.id == id)).rowcount > 0

    # use

    def count(self, workspace: str, o: Outcome) -> None:
        now, took = int(self.clock()), time.monotonic() - o.began
        key = {"start": now - now % SLOT, "model": o.model, "kind": o.kind}
        slow = next((i for i, limit in enumerate(BUCKETS) if took <= limit), len(BUCKETS))
        add = {c: 0 for c in COUNTS} | {
            "requests": 1,
            "prompt_tokens": o.prompt_tokens,
            "completion_tokens": o.completion_tokens,
            "refused": int(o.refused),
            "invented_citations": o.invented_citations,
            f"s{slow}": 1,
        }
        with self.db.begin() as c:
            _add(c, self.db, usage, key, add)
            if o.failure:
                _add(c, self.db, failures, key | {"code": o.failure}, {"n": 1})
            _add(c, self.db, spent, {"day": now // 86400, "workspace": workspace}, {"tokens": o.prompt_tokens + o.completion_tokens})

    def spent_today(self, workspace: str) -> int:
        with self.db.connect() as c:
            return c.scalar(sa.select(spent.c.tokens).where(spent.c.day == int(self.clock()) // 86400, spent.c.workspace == workspace)) or 0

    def close_slots(self, wait: int = 60) -> None:
        """Turns finished time slots into numbered reports. They stay until the control plane says that it has them.

        Slots older than the newest report are left out: they would have been counted twice or not at all."""
        with self.db.begin() as c:
            last = c.execute(sa.select(sa.func.max(reports.c.number), sa.func.max(reports.c.start))).one()
            number, newest = last[0] or 0, -1 if last[1] is None else last[1]
            ready = sa.and_(usage.c.start > newest, usage.c.start + SLOT + wait <= int(self.clock()))
            broken: dict = {}
            for r in c.execute(sa.select(failures).where(failures.c.start > newest)).mappings():
                broken.setdefault((r["start"], r["model"], r["kind"]), {})[r["code"]] = r["n"]
            slots: dict[int, list[Line]] = {}
            for r in c.execute(sa.select(usage).where(ready).order_by(usage.c.start, usage.c.model, usage.c.kind)).mappings():
                line = {k: r[k] for k in ("model", "kind", *COUNTS[:5])}
                slots.setdefault(r["start"], []).append(
                    Line(
                        **line,
                        seconds=[r[f"s{i}"] for i in range(len(BUCKETS) + 1)],
                        failures=broken.get((r["start"], r["model"], r["kind"]), {}),
                    )
                )
            for start, lines in sorted(slots.items()):
                number += 1
                c.execute(
                    reports.insert().values(
                        number=number, start=start, body=Report(number=number, start=start, lines=lines).model_dump_json(), stored=False
                    )
                )

    def waiting(self, limit: int = 100) -> list[Report]:
        with self.db.connect() as c:
            return [
                Report.model_validate_json(b)
                for b in c.scalars(sa.select(reports.c.body).where(~reports.c.stored).order_by(reports.c.number).limit(limit))
            ]

    def mark_stored(self, numbers: list[int]) -> None:
        with self.db.begin() as c:
            c.execute(reports.update().where(reports.c.number.in_(numbers)).values(stored=True))

    # settings

    def get(self, name: str) -> dict | None:
        with self.db.connect() as c:
            v = c.scalar(sa.select(facts.c.value).where(facts.c.name == name))
            return json.loads(v) if v else None

    def put(self, name: str, value: dict) -> None:
        v = {"value": json.dumps(value)}
        with self.db.begin() as c:
            c.execute(insert(self.db, facts).values(name=name, **v).on_conflict_do_update(index_elements=["name"], set_=v))

    def config(self) -> SiteConfig | None:
        c = self.get("config")
        return SiteConfig.model_validate(c) if c else None


def _add(c, db, table, key: dict, add: dict) -> None:
    c.execute(
        insert(db, table)
        .values(**key, **add)
        .on_conflict_do_update(index_elements=list(key), set_={k: table.c[k] + v for k, v in add.items()})
    )

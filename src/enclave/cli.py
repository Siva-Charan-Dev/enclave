"""Command line of both sides. Settings come from environment variables, so containers need no files."""

import argparse
import asyncio
import base64
import json
import logging
import os
import sys
import time
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from qdrant_client import QdrantClient

from .contract import SiteConfig
from .embed import CrossEncoder, FastEmbedder, HashEmbedder, Lazy
from .llm import ModelServer
from .node.store import Store
from .search import MODES, Search


def env(name: str, default: str | None = None) -> str:
    value = os.environ.get(f"ENCLAVE_{name}", default)
    if value is None:
        sys.exit(f"ENCLAVE_{name} is not set")
    return value


def make_store() -> Store:
    return Store(env("DATABASE_URL", "sqlite:///enclave.sqlite3"))


def make_server() -> ModelServer:
    return ModelServer(env("MODEL_URL", "http://127.0.0.1:11434/v1"), env("MODEL_KEY", ""))


def make_qdrant() -> QdrantClient:
    where = env("QDRANT", "qdrant-data")  # an address, a folder, or :memory:
    if where.startswith("http"):
        return QdrantClient(url=where, api_key=env("QDRANT_KEY", "") or None, timeout=30)
    return QdrantClient(where) if where == ":memory:" else QdrantClient(path=where)


def make_search() -> Search:
    if env("EMBEDDINGS", "real") == "hash":
        return Search(make_qdrant(), Lazy(HashEmbedder))
    cache = env("MODEL_CACHE", "") or None
    return Search(make_qdrant(), Lazy(lambda: FastEmbedder(cache=cache)), Lazy(lambda: CrossEncoder(cache=cache)))


def fallback() -> SiteConfig:
    names = env("MODELS", "llama3.2:3b").split(",")
    return SiteConfig(models=names, default_model=names[0], engine=env("ENGINE", "loop"), search=env("SEARCH", "rerank"))


def serve(a):
    import uvicorn

    from .node import limits, tracing
    from .node.api import create_app
    from .node.signin import SignIn

    signin = None
    if issuer := env("OIDC_ISSUER", ""):
        claims = env("OIDC_WORKSPACE_CLAIM", "workspace"), env("OIDC_GROUPS_CLAIM", "groups")
        signin = SignIn(issuer, env("OIDC_AUDIENCE"), env("OIDC_JWKS_URL"), *claims)
    app = create_app(
        make_store(),
        make_search(),
        make_server(),
        fallback(),
        [h.strip() for h in env("LINK_HOSTS", "").split(",") if h.strip()],
        signin,
        limits.connect(url) if (url := env("REDIS_URL", "")) else None,
        tracing.make_tracer(url) if (url := env("OTLP_URL", "")) else tracing.OFF,
    )
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


def control(a):
    import uvicorn

    from .control.api import create_app

    key = Ed25519PrivateKey.from_private_bytes(base64.b64decode(env("SIGNING_KEY")))
    uvicorn.run(
        create_app(env("DATABASE_URL", "sqlite:///control.sqlite3"), key, env("ADMIN_TOKEN")), host=a.host, port=a.port, log_level="info"
    )


def signing_key(_):
    print(base64.b64encode(Ed25519PrivateKey.generate().private_bytes_raw()).decode())


def make_uplink():
    from .node.uplink import Uplink

    server, qdrant = make_server(), None

    async def search():
        nonlocal qdrant
        if env("QDRANT", "").startswith("http"):  # a folder belongs to the API process alone
            qdrant = qdrant or make_qdrant()
            await asyncio.to_thread(qdrant.get_collections)

    return Uplink(make_store(), {"model_server": server.models, "search": search})


def enroll(a):
    print("enrolled as", asyncio.run(make_uplink().enroll(a.url, a.token, a.allow_http)))


def uplink(a):
    link = make_uplink()
    if a.preview:
        print(asyncio.run(link.build()).model_dump_json(indent=2))
    else:
        asyncio.run(link.sync() if a.once else link.forever(a.every))


def key(a):
    store = make_store()
    if a.action == "create":
        Search._name(a.name)  # refuses names that cannot be a workspace
        print(store.create_key(a.name, a.label, a.groups))
    elif a.action == "revoke":
        print("revoked", store.revoke_key(a.name))
    else:
        print(json.dumps(store.list_keys(), indent=2))


def ledger(a):
    store = make_store()
    if a.check:
        try:
            print(f"{store.check_ledger(a.seen)} entries, none changed")
        except ValueError as e:
            sys.exit(str(e))
    else:
        for r in store.read_ledger(a.last):
            print(r["n"], time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r["at"])), r["hash"][:12], r["body"])


def evaluate(a):
    from . import evaluate as ev

    options = {"temperature": 0, "seed": 7, "max_tokens": 1500} | ({"reasoning_effort": a.reasoning} if a.reasoning else {})
    os.environ.setdefault("ENCLAVE_QDRANT", ":memory:")
    seen = frozenset(json.loads(x)["id"] for f in a.leave_out for x in f.read_text(encoding="utf8").splitlines())
    ev.run(
        make_search(),
        make_server(),
        a.folder,
        a.modes,
        a.retrieval,
        a.answers,
        a.models,
        a.engines,
        a.passages,
        options,
        a.out,
        tuple(x == "on" for x in a.check),
        a.seed,
        seen,
    )


def attack(a):
    from .attack import run

    os.environ.setdefault("ENCLAVE_QDRANT", ":memory:")
    options = {"temperature": 0, "seed": 7, "max_tokens": 600} | ({"reasoning_effort": a.reasoning} if a.reasoning else {})
    run(make_search(), make_server(), a.folder, a.model, a.questions, options, a.out)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(prog="enclave")
    sub = p.add_subparsers(required=True)

    def command(name, run, help):
        c = sub.add_parser(name, help=help)
        c.set_defaults(run=run)
        return c

    for name, run, port, text in (("serve", serve, 8000, "site: the API"), ("control", control, 9000, "control plane")):
        c = command(name, run, text)
        c.add_argument("--host", default="127.0.0.1")
        c.add_argument("--port", type=int, default=port)
    command("signing-key", signing_key, "control plane: make a key that signs settings")
    c = command("enroll", enroll, "site: connect to the control plane with a one-time token")
    c.add_argument("url")
    c.add_argument("token")
    c.add_argument("--allow-http", action="store_true", help="only for tries on one machine")
    c = command("uplink", uplink, "site: the only process that talks to the outside")
    c.add_argument("--preview", action="store_true", help="print what would be sent, send nothing")
    c.add_argument("--once", action="store_true")
    c.add_argument("--every", type=float, default=60)
    c = command("key", key, "site: API keys")
    c.add_argument("action", choices=["create", "list", "revoke"])
    c.add_argument("name", nargs="?", default="", help="workspace to create a key for, or start of the hash to revoke")
    c.add_argument("--label", default="")
    c.add_argument("--groups", nargs="*", default=[], help="may also read documents that are limited to these groups")
    c = command("ledger", ledger, "site: everything that was sent out")
    c.add_argument("--check", action="store_true", help="look for changed or missing entries")
    c.add_argument("--seen", default="0" * 64, help="a hash the control plane has noted, to find a rewritten ledger too")
    c.add_argument("--last", type=int, default=10)
    c = command("eval", evaluate, "measure search and answers on questions with known answers")
    c.add_argument("folder", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    c.add_argument("--retrieval", type=int, default=500)
    c.add_argument("--answers", type=int, default=0)
    c.add_argument("--models", nargs="*", default=[])
    c.add_argument("--engines", nargs="*", default=["loop"])
    c.add_argument("--passages", type=int, default=5)
    c.add_argument("--reasoning", default="")
    c.add_argument("--check", nargs="+", choices=["on", "off"], default=["off"], help="ask first whether the passages hold the answer")
    c.add_argument("--seed", type=int, default=7, help="which questions are drawn")
    c.add_argument("--leave-out", nargs="*", type=Path, default=[], help="JSONL files whose questions must not be drawn")
    c = command("attack", attack, "plant instructions in documents and count how often the agent obeys")
    c.add_argument("folder", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--questions", type=int, default=40)
    c.add_argument("--reasoning", default="")
    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()

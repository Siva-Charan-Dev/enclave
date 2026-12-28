"""The API of a site. Programs written for OpenAI work with it: only the address and the key change.

`model` picks what answers: a model name goes straight to that model, "agent" answers from the workspace's documents.
"""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Collection
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import sqlalchemy as sa
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..agents import ENGINES, Delta, Finish, Run, ToolUse
from ..contract import SiteConfig
from ..links import LinkFilter
from ..llm import ModelError, ModelServer, Turn
from ..search import Passage, Search
from .limits import Slots
from .mcp import DocumentsServer
from .signin import SignIn, Unreachable
from .store import GROUP, Caller, Outcome, Store
from .tracing import OFF, Trace, TracedServer

log = logging.getLogger("enclave.api")
OPTIONS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "tool_choice",
    "response_format",
    "reasoning_effort",
)


class Function(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}}


class Tool(BaseModel):
    type: Literal["function"]
    function: Function


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=1000)
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[Tool] = Field([], max_length=64)
    n: Literal[1] = 1
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    tool_choice: str | dict | None = None
    response_format: dict | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None


class Document(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=5_000_000)
    groups: list[Annotated[str, Field(pattern=f"^{GROUP}$")]] = Field([], max_length=100)  # who may read it; empty: everyone here


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers


def _error(status: int, code: str, message: str, headers=None) -> JSONResponse:
    kind = "server_error" if status >= 500 else "rate_limit_error" if status == 429 else "invalid_request_error"
    return JSONResponse({"error": {"message": message, "type": kind, "code": code, "param": None}}, status, headers)


MODEL_ERRORS = {
    "model_unreachable": (503, "The model server cannot be reached."),
    "model_timeout": (504, "The model took too long."),
    "model_rejected": (400, "The model server refused the request."),
    "model_failed": (502, "The model server failed."),
    "search_failed": (503, "The document search failed."),
}


def create_app(
    store: Store,
    search: Search,
    server: ModelServer,
    fallback: SiteConfig,
    link_hosts: Collection[str] = (),
    signin: SignIn | None = None,
    slots: Slots | None = None,
    tracer: trace.Tracer = OFF,
) -> FastAPI:
    """`fallback` is used until the control plane has sent settings, so a site also works on its own.

    `link_hosts` may appear as links in answers of the agent. Only the client sets them, not the control plane."""
    slots = slots or Slots()

    @asynccontextmanager
    async def life(_):
        async with documents_server.running():
            yield
        await server.close()
        await slots.close()

    app = FastAPI(title="Enclave site", lifespan=life)
    registry = CollectorRegistry()
    done = Counter("enclave_requests_total", "Finished requests", ["model", "kind", "result"], registry=registry)
    tokens = Counter("enclave_tokens_total", "Tokens", ["model", "direction"], registry=registry)
    seconds = Histogram(
        "enclave_request_seconds",
        "Time until the answer is complete",
        ["model", "kind"],
        buckets=(1, 2, 5, 10, 30, 60, 120),
        registry=registry,
    )
    first = Histogram(
        "enclave_first_token_seconds",
        "Time until the first word",
        ["model", "kind"],
        buckets=(0.2, 0.5, 1, 2, 5, 10, 30),
        registry=registry,
    )
    engines = {name: make() for name, make in ENGINES.items()}
    cache = {"at": -1e9, "config": fallback}

    async def config() -> SiteConfig:
        if time.monotonic() - cache["at"] > 5:
            cache["config"], cache["at"] = await asyncio.to_thread(store.config) or fallback, time.monotonic()
        return cache["config"]

    async def caller(request: Request) -> Caller:
        """A program that serves many people has one key and says per request, in X-Enclave-Groups, for which groups it asks.
        That can only take rights away from the key, never add any."""
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        key, found = key.strip(), None
        if scheme.lower() == "bearer" and key:
            try:
                check = signin.caller if signin and not key.startswith("enc_") else store.caller
                found = await asyncio.to_thread(check, key)
            except Unreachable:
                raise Problem(503, "sign_in_unreachable", "The identity provider cannot be reached.") from None
        if not found:
            raise Problem(401, "invalid_api_key", "The API key is missing or not valid.", {"WWW-Authenticate": "Bearer"})
        narrow = request.headers.get("x-enclave-groups")
        if narrow is None:
            return found
        asked = frozenset(g.strip() for g in narrow.split(",") if g.strip())
        if not asked <= found.groups:
            raise Problem(403, "group_not_allowed", "The key does not have all of these groups.")
        return Caller(found.workspace, asked)

    Who = Annotated[Caller, Depends(caller)]

    def look_up(c: SiteConfig, who: Caller, query: str) -> list[Passage]:
        try:
            return search.find(who.workspace, query, c.passages, c.search, who.groups)
        except Exception as e:
            log.error("search failed: %s", type(e).__name__)
            raise ModelError("search_failed") from e

    async def find_for_mcp(who: Caller, query: str) -> list[Passage]:
        return await asyncio.to_thread(look_up, await config(), who, query)

    def refuse(e: Exception) -> Response:
        if isinstance(e, Problem):
            return _error(e.status, e.code, e.message, e.headers)
        log.error("sign-in failed: %s", type(e).__name__)
        return _error(503, "unavailable", "The key cannot be checked right now.")

    documents_server = DocumentsServer(store, find_for_mcp, caller, refuse)
    app.mount("/mcp", documents_server)

    @app.exception_handler(Problem)
    async def _problem(_, e: Problem):
        return _error(e.status, e.code, e.message, e.headers)

    @app.exception_handler(ModelError)
    async def _model_error(_, e: ModelError):
        return _error(MODEL_ERRORS[e.code][0], e.code, MODEL_ERRORS[e.code][1])

    @app.exception_handler(HTTPException)
    async def _http(_, e: HTTPException):
        return _error(e.status_code, "not_found" if e.status_code == 404 else "error", str(e.detail))

    @app.exception_handler(RequestValidationError)
    async def _invalid(_, e: RequestValidationError):
        x = e.errors()[0]
        return _error(400, "invalid_request", f"{'.'.join(str(p) for p in x['loc'][1:])}: {x['msg']}")

    @app.exception_handler(sa.exc.OperationalError)
    async def _database(_, __):
        return _error(503, "database_unreachable", "The database cannot be reached.")

    @app.get("/v1/models")
    async def models(_: Who):
        c = await config()
        return {"object": "list", "data": [{"id": m, "object": "model", "created": 0, "owned_by": "enclave"} for m in ["agent", *c.models]]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, who: Who, request: Request):
        c = await config()
        agent = body.model == "agent" or body.model.startswith("agent/")
        model = (body.model.partition("/")[2] or c.default_model) if agent else body.model
        if model not in c.models:
            raise Problem(404, "model_not_found", "This model is not available at this site.")
        if await asyncio.to_thread(store.spent_today, who.workspace) >= c.daily_tokens:
            raise Problem(429, "insufficient_quota", "This workspace has used its tokens for today.")
        slot = await slots.take(c.max_parallel)
        if slot is None:
            raise Problem(429, "rate_limit_exceeded", "Too many requests at once. Try again shortly.", {"Retry-After": "2"})
        options = {k: v for k in OPTIONS if (v := getattr(body, k)) is not None}
        messages = [m.model_dump(exclude_none=True) for m in body.messages]
        tools = [t.model_dump() for t in body.tools]
        kind = "invoke_agent" if agent else "chat"
        about = {"gen_ai.operation.name": kind, "gen_ai.request.model": model}
        spans = Trace(tracer, f"{kind} {model}", request.headers, **about)
        traced = TracedServer(server, spans)
        if agent:

            def find(query: str):
                with spans.step("search", **{"enclave.search.mode": c.search}) as span:
                    found = look_up(c, who, query)
                    span.set_attribute("enclave.search.results", len(found))
                    return found

            run = Run(
                traced,
                model,
                [_plain(m) for m in messages],
                find,
                c.max_steps,
                c.search_first,
                c.check,
                client_tools=tools,
                options=options,
            )
            events = _without_links(engines[c.engine].run(run), LinkFilter(link_hosts))
        else:
            events = _direct(traced, model, messages, tools, options)
        outcome = Outcome(model, "agent" if agent else "chat")
        events = _counted(events, who.workspace, outcome, slot, spans)
        head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": body.model}
        # The answer starts only once the model has said something, so a dead model server still gives a proper status code.
        opening = []
        async for e in events:
            opening.append(e)
            if not isinstance(e, ToolUse):
                break
        if body.stream:
            want = bool(body.stream_options and body.stream_options.include_usage)
            return StreamingResponse(
                _stream(opening, events, head, want),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        async for e in events:
            opening.append(e)
        end = opening[-1]
        message = {"role": "assistant", "content": end.text or None}
        if end.tool_calls:
            message["tool_calls"] = end.tool_calls
        out = {
            **head,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": end.reason, "logprobs": None}],
            "usage": _usage(end),
        }
        return out | ({"enclave": _extra(end)} if agent else {})

    async def _counted(events, who: str, o: Outcome, slot: str, spans: Trace):
        """Passes events on and counts the request once, however it ends: done, failed, or the caller hung up."""
        began, waiting = time.monotonic(), True
        o.failure = "cancelled"
        try:
            async for e in events:
                if isinstance(e, Delta) and waiting:
                    first.labels(o.model, o.kind).observe(time.monotonic() - began)
                    waiting = False
                if isinstance(e, Finish):
                    o.failure, o.refused, o.invented_citations = None, e.refused, len(e.invented)
                    o.prompt_tokens, o.completion_tokens = e.usage.prompt, e.usage.completion
                yield e
        except ModelError as e:
            o.failure = e.code
            raise
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as e:
            o.failure = "internal"
            log.error("request failed: %s", type(e).__name__)  # the message could hold text of the client
            raise ModelError("model_failed") from e
        finally:
            done.labels(o.model, o.kind, o.failure or "ok").inc()
            seconds.labels(o.model, o.kind).observe(time.monotonic() - began)
            tokens.labels(o.model, "in").inc(o.prompt_tokens)
            tokens.labels(o.model, "out").inc(o.completion_tokens)
            used = {"gen_ai.usage.input_tokens": o.prompt_tokens, "gen_ai.usage.output_tokens": o.completion_tokens}
            spans.end(o.failure, **used, **{"enclave.refused": o.refused})
            await asyncio.shield(asyncio.gather(slots.give_back(slot), asyncio.to_thread(store.count, who, o)))

    @app.get("/v1/documents")
    async def list_documents(who: Who):
        found = await asyncio.to_thread(store.documents, who.workspace)
        return {"object": "list", "data": [d for d in found if who.may_read(d)]}

    @app.put("/v1/documents/{id}")
    async def put_document(id: str, body: Document, who: Who):
        if not 1 <= len(id) <= 100:
            raise Problem(400, "invalid_request", "The id has to have 1 to 100 characters.")
        if not who.groups.issuperset(body.groups):
            raise Problem(403, "group_not_allowed", "A key can only give a document groups that it has itself.")
        groups = sorted(set(body.groups))
        sha = hashlib.sha256(json.dumps([body.title, body.text, groups]).encode()).hexdigest()

        def save():
            old = store.document(who.workspace, id)
            if old and not who.may_read(old):
                raise Problem(403, "group_not_allowed", "This id belongs to a document that this key may not change.")
            if old and old["sha256"] == sha:
                return old | {"changed": False}
            n = search.add(who.workspace, id, body.title, body.text, groups)
            store.save_document(who.workspace, id, body.title, sha, n, groups)
            return store.document(who.workspace, id) | {"changed": True}

        return await asyncio.to_thread(save)

    @app.delete("/v1/documents/{id}", status_code=204)
    async def delete_document(id: str, who: Who):
        old = await asyncio.to_thread(store.document, who.workspace, id)
        if old and not who.may_read(old):
            raise Problem(403, "group_not_allowed", "This id belongs to a document that this key may not change.")
        await asyncio.to_thread(search.remove, who.workspace, id)
        if not await asyncio.to_thread(store.forget_document, who.workspace, id):
            raise Problem(404, "not_found", "There is no such document.")
        return Response(status_code=204)

    @app.get("/healthz")
    async def alive():
        return {"ok": True}

    @app.get("/readyz")
    async def ready():
        await config()
        try:
            await asyncio.to_thread(store.get, "config")
            await server.models()
        except (ModelError, sa.exc.SQLAlchemyError):
            raise Problem(503, "not_ready", "The database or the model server cannot be reached.") from None
        return {"ok": True}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


async def _without_links(events, links: LinkFilter):
    async for e in events:
        if isinstance(e, Delta):
            if text := links.feed(e.text):
                yield Delta(text)
            continue
        if rest := links.end():
            yield Delta(rest)
        if isinstance(e, Finish):
            e.links_removed = links.removed
            e.text = LinkFilter(links.allowed).clean(e.text)
        yield e


async def _direct(server: ModelServer, model, messages, tools, options):
    async for part in server.chat(model, messages, tools or None, **options):
        if isinstance(part, Turn):
            reason = "tool_calls" if part.tool_calls else part.finish
            yield Finish(reason, part.text, part.usage, part.tool_calls, steps=1)
        else:
            yield part


def _plain(m: dict) -> dict:
    """Some clients send text as a list of parts. The agent only reads text."""
    if isinstance(m.get("content"), list):
        return m | {"content": "\n".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")}
    return m


def _usage(end: Finish) -> dict:
    return {
        "prompt_tokens": end.usage.prompt,
        "completion_tokens": end.usage.completion,
        "total_tokens": end.usage.prompt + end.usage.completion,
    }


def _extra(end: Finish) -> dict:
    """An addition to the OpenAI format, which its clients ignore."""
    cited = [
        {"number": n, "document": end.sources[n - 1].document_id, "title": end.sources[n - 1].title, "text": end.sources[n - 1].text}
        for n in end.cited
    ]
    return {
        "citations": cited,
        "invented_citations": end.invented,
        "refused": end.refused,
        "steps": end.steps,
        "links_removed": end.links_removed,
    }


async def _stream(opening, events, head: dict, want_usage: bool):
    def chunk(delta: dict, reason=None, **more) -> str:
        return (
            "data: "
            + json.dumps(
                {**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}], **more},
                ensure_ascii=False,
            )
            + "\n\n"
        )

    async def everything():
        for e in opening:
            yield e
        async for e in events:
            yield e

    yield chunk({"role": "assistant", "content": ""})
    try:
        async for e in everything():
            if isinstance(e, Delta):
                yield chunk({"content": e.text})
            elif isinstance(e, ToolUse):
                yield chunk({}, enclave={"tool": e.name, "query": e.query, "results": e.results})
            else:
                if e.tool_calls:
                    yield chunk({"tool_calls": [{"index": i, **c} for i, c in enumerate(e.tool_calls)]})
                yield chunk({}, e.reason, **({"enclave": _extra(e)} if e.sources else {}))
                if want_usage:
                    yield "data: " + json.dumps({**head, "object": "chat.completion.chunk", "choices": [], "usage": _usage(e)}) + "\n\n"
    except ModelError as e:  # the status 200 is out already, so the error goes into the stream
        yield "data: " + json.dumps({"error": {"message": MODEL_ERRORS[e.code][1], "type": "server_error", "code": e.code}}) + "\n\n"
        return
    yield "data: [DONE]\n\n"

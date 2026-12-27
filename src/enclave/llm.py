"""Talks to the model server. vLLM, SGLang and Ollama all offer the OpenAI chat API, so one client is enough."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx


class ModelError(Exception):
    """The model server failed. `code` is one of a fixed set, as it may be reported to the control plane."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code


@dataclass
class Usage:
    prompt: int = 0
    completion: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt += other.prompt
        self.completion += other.completion


@dataclass
class Delta:
    """A piece of the answer."""

    text: str


@dataclass
class Turn:
    """One complete reply of the model."""

    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish: str = "stop"
    usage: Usage = field(default_factory=Usage)

    def message(self) -> dict:
        out: dict = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            out["tool_calls"] = self.tool_calls
        return out


class ModelServer:
    def __init__(self, url: str, key: str = "", timeout: float = 300, transport: httpx.AsyncBaseTransport | None = None):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.AsyncClient(
            base_url=url.rstrip("/"), headers=headers, timeout=httpx.Timeout(timeout, connect=5), transport=transport
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def models(self) -> list[str]:
        try:
            r = await self._http.get("/models", timeout=5)
            r.raise_for_status()
            return [m["id"] for m in r.json()["data"]]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise ModelError("model_unreachable", str(e)) from e

    async def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None, **options) -> AsyncIterator[Delta | Turn]:
        """Yields pieces of text as they come, then the whole turn as the last item."""
        body = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **options}
        if tools:
            body["tools"] = tools
        turn, calls, complete = Turn(), {}, False
        try:
            async with self._http.stream("POST", "/chat/completions", json=body) as r:
                if r.status_code >= 400:
                    detail = (await r.aread()).decode(errors="replace")[:500]
                    raise ModelError("model_rejected" if r.status_code < 500 else "model_failed", detail)
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        complete = True
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:  # some servers fail in the middle of a stream with status 200
                        raise ModelError("model_failed", str(chunk["error"])[:500])
                    if u := chunk.get("usage"):
                        turn.usage = Usage(u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0)
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if text := delta.get("content"):
                            turn.text += text
                            yield Delta(text)
                        for part in delta.get("tool_calls") or []:
                            _merge(calls, part)
                        if choice.get("finish_reason"):
                            turn.finish, complete = choice["finish_reason"], True
        except httpx.TimeoutException as e:
            raise ModelError("model_timeout", str(e)) from e
        except httpx.HTTPError as e:
            raise ModelError("model_unreachable", str(e)) from e
        except json.JSONDecodeError as e:
            raise ModelError("model_failed", "the model server sent broken JSON") from e
        if not complete:
            raise ModelError("model_failed", "the model server ended the answer too early")
        turn.tool_calls = list(calls.values())
        yield turn


def _merge(calls: dict, part: dict) -> None:
    """Tool calls arrive in pieces. Pieces with the same index belong together, but some servers give every call index 0 and a new id."""
    key = part.get("index", 0)
    if part.get("id") and key in calls and calls[key]["id"] != part["id"]:
        key = next((k for k, c in calls.items() if c["id"] == part["id"]), max(calls) + 1)
    elif not part.get("id") and key not in calls and calls:
        key = max(calls)
    fn = part.get("function") or {}
    call = calls.setdefault(key, {"id": part.get("id") or f"call_{key}", "type": "function", "function": {"name": "", "arguments": ""}})
    call["function"]["name"] += fn.get("name") or ""
    args = fn.get("arguments") or ""
    call["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args)

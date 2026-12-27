"""A model server that plays back prepared turns, in the wire format of the real ones."""

import json

import httpx

from enclave.llm import ModelServer


def call(name="search_documents", id="c1", **args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeModel:
    """Each item of `turns` is a text, a list of tool calls, or a status code to fail with."""

    def __init__(self, *turns, cut=False):
        self.turns, self.requests, self.cut = list(turns), [], cut

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "small"}, {"id": "large"}]})
        self.requests.append(json.loads(request.content))
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(turn, int):
            return httpx.Response(turn, text="broken")
        chunks = []
        if isinstance(turn, str):
            chunks = [{"choices": [{"delta": {"content": w}}]} for w in turn.split(" ") for w in (w + " ",)]
            chunks[-1]["choices"][0]["delta"]["content"] = turn.split(" ")[-1]
        else:
            for i, c in enumerate(turn):  # arguments arrive in two pieces
                a = c["function"]["arguments"]
                chunks.append(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": i, "id": c["id"], "function": {"name": c["function"]["name"], "arguments": a[:5]}}
                                    ]
                                }
                            }
                        ]
                    }
                )
                chunks.append({"choices": [{"delta": {"tool_calls": [{"index": i, "function": {"arguments": a[5:]}}]}}]})
        if not self.cut:
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop" if isinstance(turn, str) else "tool_calls"}]})
            chunks.append({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("" if self.cut else "data: [DONE]\n\n")
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    def server(self) -> ModelServer:
        return ModelServer("http://model/v1", transport=httpx.MockTransport(self))

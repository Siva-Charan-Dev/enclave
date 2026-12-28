"""A tiny stand-in for a model server, for checks on machines without a GPU. It quotes the first passage it was given.

python scripts/fake_model.py 0.0.0.0 11434
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send("application/json", json.dumps({"data": [{"id": "fake"}]}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        passage = re.search(r"\[1\] .*\n(?:> )?(.*)", next((m["content"] for m in reversed(body["messages"]) if m["role"] == "tool"), ""))
        text = f"{passage[1]} [1]" if passage else "I can't find this in the documents."
        chunks = [{"choices": [{"delta": {"content": w + " "}}]} for w in text.split()]
        chunks += [
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": len(text.split())}},
        ]
        self._send("text/event-stream", "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")

    def _send(self, kind, text):
        raw = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer((sys.argv[1], int(sys.argv[2])), Handler).serve_forever()

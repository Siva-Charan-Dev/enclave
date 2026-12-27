"""Turns text into vectors, and judges how well a passage answers a question. Both run on the CPU at the site."""

import hashlib
import re
import threading
from collections import Counter
from typing import Protocol

import numpy as np

WORD = re.compile(r"\w+", re.UNICODE)
# Left out of the word index, as they appear everywhere.
STOP = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the their this to was were what when where which who will with".split()  # noqa: E501
)


class Embedder(Protocol):
    name: str
    dim: int

    def passages(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedder:
    """A real embedding model through ONNX, without PyTorch."""

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5", cache: str | None = None):
        from fastembed import TextEmbedding

        self.name, self._model = name, TextEmbedding(name, cache_dir=cache)
        self.dim = len(self.query("size"))

    def passages(self, texts):
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def query(self, text):
        return next(iter(self._model.query_embed(text))).tolist()


class CrossEncoder:
    """Reads question and passage together: slower than comparing vectors, but better at the order."""

    def __init__(self, name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(name, cache_dir=cache)

    def score(self, query, texts):
        return [float(s) for s in self._model.rerank(query, texts)]


class HashEmbedder:
    """No model: counts hashed letter groups. For tests and for trying things out offline, not for real search."""

    name, dim = "hash", 256

    def query(self, text):
        v = np.zeros(self.dim)
        for w in WORD.findall(text.lower()):
            for i in range(max(1, len(w) - 2)):
                v[int.from_bytes(hashlib.blake2b(w[i : i + 3].encode(), digest_size=4).digest()) % self.dim] += 1
        n = np.linalg.norm(v)
        return (v / n if n else v + 1 / self.dim**0.5).tolist()

    def passages(self, texts):
        return [self.query(t) for t in texts]


class Lazy:
    """Loads a model on first use, once, even when several requests ask at the same time."""

    def __init__(self, make):
        self._make, self._lock, self._value = make, threading.Lock(), None

    def __call__(self):
        with self._lock:
            if self._value is None:
                self._value = self._make()
            return self._value


def terms(text: str) -> Counter:
    return Counter(_stem(w) for w in WORD.findall(text.lower()) if w not in STOP)


def _stem(w: str) -> str:
    """Only plurals: enough to let "invoices" find "invoice" without mixing up different words."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def term_id(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest())

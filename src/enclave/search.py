"""Search over a workspace's documents: words (BM25) and meaning (vectors), fused by rank, then reranked.

Every passage carries the groups that may read it. The filter runs inside both searches, before ranking: a passage the caller
may not read is never a candidate, so it cannot reach the reranker or the model.

Each workspace has its own Qdrant collection. A forgotten filter can therefore never show one team the documents of another,
and word rarity is counted per workspace, so it does not leak across either.
"""

import contextlib
import re
import threading
import uuid
from collections.abc import Collection
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .embed import Embedder, Reranker, term_id, terms

K1, B, AVG_WORDS = 1.2, 0.75, 120  # BM25. The average length is fixed, so adding documents does not change old vectors
RRF_K = 60  # how fast rank loses weight; 60 is the value from the original paper
EVERYONE = "*"  # cannot be the name of a group
MODES = ("bm25", "dense", "hybrid", "rerank")


@dataclass(frozen=True)
class Passage:
    id: str
    document_id: str
    title: str
    text: str
    score: float


def split(text: str, words: int = 180, overlap: int = 30) -> list[str]:
    """Cuts at paragraphs and sentences where possible. Neighbours share a few words, so no fact is cut in half."""
    pieces: list[list[str]] = []
    for part in re.split(r"\n\s*\n", text):
        w = part.split()
        if len(w) <= words:
            pieces.append(w)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(w)):
            s = sentence.split()
            pieces += [s[i : i + words] for i in range(0, len(s), words)]
    out, now = [], []
    for p in (p for p in pieces if p):
        if now and len(now) + len(p) > words:
            out.append(" ".join(now))
            keep = min(overlap, max(0, words - len(p)))
            now = now[-keep:] if keep else []
        now = now + p
    return out + ([" ".join(now)] if now else [])


def fuse(*rankings: list[str]) -> list[tuple[str, float]]:
    """Reciprocal rank fusion. Uses only ranks, as the scores of BM25 and of vectors cannot be compared."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            score[key] = score.get(key, 0) + 1 / (RRF_K + rank)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


class Search:
    def __init__(self, client: QdrantClient, embedder, reranker=None):
        """`embedder` and `reranker` are functions that return the model, so it is loaded only when needed."""
        self._db, self._embedder, self._reranker, self._writing = client, embedder, reranker, threading.RLock()
        # Qdrant's local mode, for laptops and tests, cannot handle several threads. A real server can, and must not be slowed down.
        self._local = hasattr(client._client, "collections")
        self._reading = self._writing if self._local else contextlib.nullcontext()

    @staticmethod
    def _name(workspace: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", workspace):
            raise ValueError("bad workspace name")
        return f"ws_{workspace}"

    def _ensure(self, workspace: str) -> str:
        name, e = self._name(workspace), self._embedder()
        with self._writing:
            if not self._db.collection_exists(name):
                self._db.create_collection(
                    name,
                    vectors_config={"dense": models.VectorParams(size=e.dim, distance=models.Distance.COSINE)},
                    sparse_vectors_config={"words": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                )
                if not self._local:
                    self._db.create_payload_index(name, "groups", models.PayloadSchemaType.KEYWORD)
        return name

    def add(self, workspace: str, document_id: str, title: str, text: str, groups: Collection[str] = ()) -> int:
        """Writes the new passages before it removes old ones, so a replaced document never disappears from search."""
        name, chunks = self._ensure(workspace), split(text)
        full = [f"{title}\n{c}" for c in chunks]
        vectors = self._embedder().passages(full) if full else []
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={"dense": v, "words": _words(f)},
                payload={"document_id": document_id, "title": title, "text": c, "n": i, "groups": sorted(groups) or [EVERYONE]},
            )
            for i, (c, f, v) in enumerate(zip(chunks, full, vectors, strict=True))
        ]
        with self._writing:
            old = self._ids(name, document_id)
            for i in range(0, len(points), 128):
                self._db.upsert(name, points[i : i + 128], wait=True)
            if old:
                self._db.delete(name, models.PointIdsList(points=old), wait=True)
        return len(points)

    def _ids(self, name: str, document_id: str) -> list:
        out, offset = [], None
        while True:
            batch, offset = self._db.scroll(name, scroll_filter=_only(document_id), limit=1000, offset=offset, with_payload=False)
            out += [p.id for p in batch]
            if offset is None:
                return out

    def remove(self, workspace: str, document_id: str) -> None:
        name = self._name(workspace)
        with self._writing:
            if self._db.collection_exists(name):
                self._db.delete(name, models.FilterSelector(filter=_only(document_id)), wait=True)

    def find(
        self, workspace: str, query: str, k: int = 5, mode: str = "rerank", groups: Collection[str] = (), candidates: int = 30
    ) -> list[Passage]:
        """Without `groups`, only what the whole workspace may read. Passages without any mark are shown to nobody."""
        name, found = self._name(workspace), {}
        meaning = self._embedder().query(query) if mode != "bm25" else None
        allowed = models.Filter(must=[models.FieldCondition(key="groups", match=models.MatchAny(any=[EVERYONE, *groups]))])
        with self._reading:
            if not self._db.collection_exists(name):
                return []

            def ask(vector, using) -> list[str]:
                hits = self._db.query_points(
                    name, query=vector, using=using, query_filter=allowed, limit=max(k, candidates), with_payload=True
                ).points
                found.update({str(h.id): h.payload for h in hits})
                return [str(h.id) for h in hits]

            words = models.SparseVector(indices=(ids := [term_id(t) for t in terms(query)]), values=[1.0] * len(ids))
            by_words = ask(words, "words") if mode != "dense" and ids else []
            by_meaning = ask(meaning, "dense") if meaning else []
        ranked = fuse(by_words, by_meaning)
        if mode == "rerank" and self._reranker and ranked:
            ranked = ranked[:candidates]
            scores = self._reranker().score(query, [f"{found[i]['title']}\n{found[i]['text']}" for i, _ in ranked])
            ranked = sorted(((i, s) for (i, _), s in zip(ranked, scores, strict=True)), key=lambda x: -x[1])
        return [Passage(i, found[i]["document_id"], found[i]["title"], found[i]["text"], s) for i, s in ranked[:k]]


def _only(document_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])


def _words(text: str) -> models.SparseVector:
    """The part of BM25 that depends on the passage. Qdrant multiplies it with the rarity of the word at query time."""
    t = terms(text)
    norm = K1 * (1 - B + B * sum(t.values()) / AVG_WORDS)
    weight: dict[int, float] = {}
    for w, n in t.items():
        weight[term_id(w)] = n * (K1 + 1) / (n + norm)
    return models.SparseVector(indices=list(weight), values=list(weight.values()))


__all__ = ["MODES", "Embedder", "Passage", "Reranker", "Search", "fuse", "split"]

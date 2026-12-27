"""Measures a setup on questions with known answers: does search find the passage, is the answer right, does it cite, does it
refuse when the documents hold no answer, and how long does it take?

corpus.jsonl:    {"id", "title", "text"}
questions.jsonl: {"id", "question", "relevant": [document ids], "answers": [accepted texts]}; no answers = not answerable
"""

import asyncio
import itertools
import json
import random
import re
import string
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from .agents import ENGINES, Delta, Run
from .llm import ModelServer
from .search import Search

WORKSPACE = "eval"


def load(folder: Path) -> tuple[list[dict], list[dict]]:
    return tuple(
        [json.loads(x) for x in (folder / f).read_text(encoding="utf8").splitlines() if x] for f in ("corpus.jsonl", "questions.jsonl")
    )


def index(search: Search, corpus: list[dict]) -> int:
    return sum(search.add(WORKSPACE, d["id"], d["title"], d["text"]) for d in corpus)


def normal(text: str) -> str:
    """As in the SQuAD scorer: lower case, no punctuation, no articles."""
    text = "".join(" " if c in string.punctuation else c for c in text.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains(answer: str, accepted: list[str]) -> bool:
    a = f" {normal(re.sub(r'\[[\d, ]+\]', ' ', answer))} "
    return any(f" {normal(x)} " in a for x in accepted if normal(x))


def percentile(values: list[float], p: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))]


def interval(values: list[float], repeats: int = 2000) -> list[float]:
    """95% range of the mean, by drawing the questions again with replacement."""
    rng, n = random.Random(0), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(repeats))
    return [round(means[int(0.025 * repeats)], 3), round(means[int(0.975 * repeats)], 3)]


def share(values: list) -> dict:
    v = [float(x) for x in values]
    return {"value": round(sum(v) / len(v), 3), "range": interval(v), "n": len(v)} if v else {"value": None, "range": None, "n": 0}


def seconds(values: list[float]) -> dict:
    return {"p50": round(percentile(values, 0.5), 3), "p95": round(percentile(values, 0.95), 3)}


def retrieval(search: Search, questions: list[dict], modes: list[str], k: int = 10) -> dict:
    """Every mode gets the same questions, so differences are compared question by question."""
    asked, out, ranks = [q for q in questions if q["relevant"]], {}, {}
    search.find(WORKSPACE, "warm up", mode="rerank")
    for mode in modes:
        took, ranks[mode] = [], []
        for q in asked:
            began = time.perf_counter()
            hits = search.find(WORKSPACE, q["question"], k * 3, mode, candidates=max(30, k * 3))
            took.append(time.perf_counter() - began)
            docs = list(dict.fromkeys(h.document_id for h in hits))[:k]
            ranks[mode].append(next((i for i, d in enumerate(docs, 1) if d in q["relevant"]), 0))
        r = ranks[mode]
        out[mode] = {
            "hit@1": share([x == 1 for x in r]),
            "hit@5": share([1 <= x <= 5 for x in r]),
            "mrr@10": share([1 / x if x else 0 for x in r]),
            "seconds": seconds(took),
        }
    base = modes[0]
    for mode in modes[1:]:
        gain = [(1 / b if b else 0) - (1 / a if a else 0) for a, b in zip(ranks[base], ranks[mode], strict=True)]
        out[mode][f"mrr@10 gain over {base}"] = share(gain)
    return out


async def answers(
    server: ModelServer,
    search: Search,
    questions: list[dict],
    model: str,
    engine: str,
    mode: str,
    passages: int,
    options: dict,
    log: Callable = print,
    check: bool = False,
) -> tuple[dict, list[dict]]:
    """One question at a time, so the times are those of a single user."""
    eng, rows = ENGINES[engine](), []
    async for _ in server.chat(model, [{"role": "user", "content": "Say ok."}], None, **options):  # loads the model
        pass
    for i, q in enumerate(questions, 1):
        began, first, end = time.perf_counter(), None, None
        run = Run(
            server,
            model,
            [{"role": "user", "content": q["question"]}],
            lambda x: search.find(WORKSPACE, x, passages, mode),
            check=check,
            options=options,
        )
        async for end in eng.run(run):
            if first is None and isinstance(end, Delta):
                first = time.perf_counter() - began
        docs = {end.sources[n - 1].document_id for n in end.cited}
        rows.append(
            {
                "id": q["id"],
                "answerable": bool(q["answers"]),
                "answer": end.text,
                "refused": end.refused,
                "right": bool(q["answers"]) and not end.refused and contains(end.text, q["answers"]),
                "found": any(s.document_id in q["relevant"] for s in end.sources),
                "cited": bool(end.cited),
                "cited_right": bool(docs & set(q["relevant"])),
                "invented": len(end.invented),
                "first": first,
                "total": time.perf_counter() - began,
                "tokens": [end.usage.prompt, end.usage.completion],
            }
        )
        if i % 50 == 0:
            log(f"{model} {engine} {i}/{len(questions)}")
    return summary(rows), rows


def summary(rows: list[dict]) -> dict:
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    said = [r for r in yes if not r["refused"]]
    return {
        "right answers, of answerable questions": share([r["right"] for r in yes]),
        "right answers, when search found the document": share([r["right"] for r in yes if r["found"]]),
        "refused although answerable": share([r["refused"] for r in yes]),
        "refused, of questions without an answer": share([r["refused"] for r in no]),
        "answers with a citation": share([r["cited"] for r in said]),
        "cited the right document, of cited answers": share([r["cited_right"] for r in said if r["cited"]]),
        "answers with an invented citation": share([r["invented"] > 0 for r in rows if not r["refused"]]),
        "seconds to the first word": seconds([r["first"] if r["first"] is not None else r["total"] for r in rows]),
        "seconds in total": seconds([r["total"] for r in rows]),
    }


def sample(questions: list[dict], n: int, seed: int = 7, leave_out: frozenset = frozenset()) -> list[dict]:
    """Half answerable, half not, in mixed order. Questions that were used to choose something have to be left out."""
    rng, questions = random.Random(seed), [q for q in questions if q["id"] not in leave_out]
    yes, no = [q for q in questions if q["answers"]], [q for q in questions if not q["answers"]]
    half = min(n // 2, len(no))
    picked = rng.sample(yes, min(n - half, len(yes))) + rng.sample(no, half)
    rng.shuffle(picked)
    return picked


def run(
    search: Search,
    server: ModelServer | None,
    folder: Path,
    modes: list[str],
    retrieval_n: int,
    answers_n: int,
    models: list[str],
    engines: list[str],
    passages: int,
    options: dict,
    out: Path,
    checks: tuple[bool, ...] = (False,),
    seed: int = 7,
    leave_out: frozenset = frozenset(),
) -> dict:
    corpus, questions = load(folder)
    began = time.perf_counter()
    n = index(search, corpus)
    result = {"documents": len(corpus), "passages": n, "seconds to index": round(time.perf_counter() - began, 1)}
    print(result, flush=True)
    asked = [q for q in questions if q["relevant"] and (q["answers"] or not any(x["answers"] for x in questions))]
    if retrieval_n:
        result["search"] = retrieval(search, random.Random(7).sample(asked, min(retrieval_n, len(asked))), modes)
        print(json.dumps(result["search"], indent=1), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    async def all_answers():
        asked = sample(questions, answers_n, seed, leave_out)
        for model, engine, check in itertools.product(models, engines, checks):
            name = f"{model}, {engine}, {'with' if check else 'without'} check"
            s, rows = await answers(server, search, asked, model, engine, modes[-1], passages, options, partial(print, flush=True), check)
            result.setdefault("answers", {})[name] = s
            file = out.with_name(f"{out.stem}-{re.sub(r'[^a-z0-9.]+', '-', name.lower())}.jsonl")
            file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
            print(name, json.dumps(s, indent=1), flush=True)

    if models and server:
        asyncio.run(all_answers())
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    return result

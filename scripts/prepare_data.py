"""Turns two public data sets into the files that `enclave eval` reads.

    python scripts/prepare_data.py squad dev-v2.0.json data/squad       # https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0)
    python scripts/prepare_data.py scifact scifact.zip data/scifact     # https://github.com/beir-cellar/beir (SciFact, CC BY-NC 2.0)

The data itself is not part of this repository.
"""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path


def squad(source: Path):
    corpus, questions = [], []
    for a, article in enumerate(json.loads(source.read_text(encoding="utf8"))["data"]):
        for n, paragraph in enumerate(article["paragraphs"]):
            id = f"{a}-{n}"
            corpus.append({"id": id, "title": article["title"].replace("_", " "), "text": paragraph["context"]})
            for q in paragraph["qas"]:
                answers = [] if q["is_impossible"] else sorted({x["text"] for x in q["answers"]})
                questions.append({"id": q["id"], "question": q["question"].strip(), "relevant": [id], "answers": answers})
    return corpus, questions


def scifact(source: Path):
    with zipfile.ZipFile(source) as z:

        def lines(name):
            return io.TextIOWrapper(z.open(f"scifact/{name}"), encoding="utf8")

        corpus = [{"id": d["_id"], "title": d["title"], "text": d["text"]} for d in map(json.loads, lines("corpus.jsonl"))]
        text = {q["_id"]: q["text"] for q in map(json.loads, lines("queries.jsonl"))}
        relevant: dict[str, list[str]] = {}
        for row in csv.DictReader(lines("qrels/test.tsv"), delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], []).append(row["corpus-id"])
    return corpus, [{"id": q, "question": text[q], "relevant": docs, "answers": []} for q, docs in relevant.items()]


if __name__ == "__main__":
    kind, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    corpus, questions = {"squad": squad, "scifact": scifact}[kind](source)
    target.mkdir(parents=True, exist_ok=True)
    for name, rows in (("corpus", corpus), ("questions", questions)):
        (target / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    print(len(corpus), "documents,", len(questions), "questions")

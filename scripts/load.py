"""Measures how fast a model server answers several users at once, with long prompts as in document questions.

python scripts/load.py http://127.0.0.1:8000/v1 MODEL data/squad --out results/load-vllm.json

Every prompt starts with other passages, so that no server can reuse work from an earlier prompt.
"""

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enclave.llm import Delta, ModelServer  # noqa: E402

TASK = "\n\nExplain in detail, in at least 400 words, what these passages say."


def passages(folder: Path) -> list[str]:
    lines = (folder / "corpus.jsonl").read_text(encoding="utf8").splitlines()
    return [json.loads(x)["text"] for x in lines]


async def ask(server: ModelServer, model: str, prompt: str, tokens: int) -> dict:
    start, first, turn = time.perf_counter(), None, None
    async for part in server.chat(model, [{"role": "user", "content": prompt}], temperature=0, max_tokens=tokens, reasoning_effort="none"):
        if isinstance(part, Delta):
            first = first or time.perf_counter() - start
        else:
            turn = part
    return {"first": first, "seconds": time.perf_counter() - start, "prompt": turn.usage.prompt, "written": turn.usage.completion}


async def user(server: ModelServer, a, jobs, done: list) -> None:
    for prompt in jobs:
        done.append(await ask(server, a.model, prompt, a.tokens))


async def main(a) -> None:
    texts = passages(a.folder)
    random.Random(7).shuffle(texts)
    prompts = iter("\n\n".join(texts[i : i + 5]) + TASK for i in range(0, len(texts) - 5, 5))
    server = ModelServer(a.url)
    await asyncio.gather(*(ask(server, a.model, next(prompts), 20) for _ in range(max(a.users))))  # load the model first
    out = []
    for users in a.users:
        jobs = iter([next(prompts) for _ in range(max(users * a.rounds, 6))])
        done = []
        start = time.perf_counter()
        await asyncio.gather(*(user(server, a, jobs, done) for _ in range(users)))
        seconds = time.perf_counter() - start
        out.append(
            {
                "users": users,
                "requests": len(done),
                "tokens_per_second": round(sum(d["written"] for d in done) / seconds, 1),
                "first_word_median": round(statistics.median(d["first"] for d in done), 2),
                "answer_median": round(statistics.median(d["seconds"] for d in done), 2),
                "prompt_tokens_mean": round(statistics.mean(d["prompt"] for d in done)),
                "written_tokens_mean": round(statistics.mean(d["written"] for d in done)),
            }
        )
        print(out[-1], flush=True)
    await server.close()
    if a.out:
        a.out.write_text(json.dumps({"model": a.model, "runs": out}, indent=1) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("model")
    p.add_argument("folder", type=Path)
    p.add_argument("--users", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--out", type=Path)
    asyncio.run(main(p.parse_args()))

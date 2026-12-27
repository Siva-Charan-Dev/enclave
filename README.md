# Enclave

Run language models, document search and AI agents **inside a client's own network**, and still manage all sites from one place, **without seeing any content**.

Many companies cannot send documents to an outside AI service. Installing everything at their site solves that, but then somebody has to operate dozens of sites blind.
Enclave splits the two: questions, documents and answers stay at the site. The site calls out, reports counts, and gets signed settings back. Nobody can call in.

```mermaid
flowchart LR
  subgraph client["Client's own network"]
    app["Programs"] --> api["Enclave API"] --> model["Model server"]
    api --> data[("Documents, keys, use")]
    data --- up["Uplink"]
  end
  up -- "only counts" --> control["Control plane"]
  control -. "signed settings" .-> up
```

## What it does

- **OpenAI-compatible API**, with streaming and tool calls. Existing programs change only the address and the key.
- **Agent that answers from documents**, cites the passages, and says when the documents hold no answer. It has two interchangeable engines, a plain loop and LangGraph, that pass the same tests.
- **Search** by words and by meaning, fused by rank and reranked. Each team has its own collection.
- **Central control** of clients, sites, models, limits and engines, with a view of the whole fleet.
- **A border you can read**: everything that can leave is defined in [`contract.py`](src/enclave/contract.py), and no field in it can hold free text.

## Try it

With [Ollama](https://ollama.com) running and `llama3.2:3b` pulled:

```sh
pip install -e ".[dev]"
python scripts/demo.py llama3.2:3b     # or "fake", to try it without a model
```

This starts a control plane and a client site, connects them, adds three documents, asks questions, and prints everything that left the site. The first start downloads two small search models (about 150 MB).

To use it from a program:

```sh
enclave key create hr                  # prints a key for the workspace "hr"
enclave serve
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="enc_...")
answer = client.chat.completions.create(model="agent", messages=[{"role": "user", "content": "How many days of leave do I get?"}])
print(answer.choices[0].message.content, answer.enclave["citations"])
```

[`compose.yaml`](compose.yaml) runs a site with PostgreSQL and Qdrant. [`charts/enclave-site`](charts/enclave-site) installs one on Kubernetes, with network rules that let only the uplink out.

## How well it works

**Search.** How often the right document is first, or among the first five:

| | SQuAD, 500 questions | | SciFact, 300 questions | | Time |
| --- | --- | --- | --- | --- | --- |
| | first | top 5 | first | top 5 | (SQuAD) |
| Words (BM25) | 82% | 94% | 55% | 75% | 2 ms |
| Meaning (vectors) | 69% | 92% | 61% | 79% | 6 ms |
| Both, fused | 79% | 97% | 60% | 80% | 9 ms |
| Both, fused and reranked | **88%** | **99%** | 60% | 80% | 850 ms |

Neither words nor meaning wins everywhere, but the mix is among the best on both. Reranking helps on SQuAD and does nothing on scientific text, for almost a second on the processor. It is a setting per site.

**Answers.** On 400 fresh SQuAD questions, half of them traps that the documents do not answer, with `qwen3.5:9b` on a desktop graphics card:

| | Without check | With check |
| --- | --- | --- |
| Answered correctly, of answerable questions | **88%** | 67% |
| Refused, of questions without an answer | 35% | **92%** |
| Handled correctly overall | 61% | **79%** (gain 12 to 24 points) |
| Answerable questions refused by mistake | **1%** | 28% |
| Answers that cite a passage / the right document | 100% / 97% | 100% / 96% |
| Time to the first word, median | 1.6 s | 1.5 s |

The check asks the model first whether the passages hold the answer at all. It is a trade: many fewer wrong answers, but also fewer right ones. Counting only right and wrong, it pays off when more than about a quarter
of the questions have no answer in the documents, or when a wrong answer is worse than none. So it is a setting per site, and off by default. Small models are too strict with it: `llama3.2:3b` refuses even easy questions.
On the questions used to choose it, it looked better (16% refused by mistake) than on these fresh ones.

The smaller `llama3.2:3b` is weaker: 65% answered correctly without the check, and only 70% of its answers cite anything. Both engines gave the same results. [All numbers, and what to keep in mind](results/README.md).

## What is checked

- The tests drive the API with OpenAI's own library, cut connections in the middle, and forge settings.
- One test puts a marker into everything a client can type, provokes errors, and searches every byte that was sent.
- On GitHub the tests also run on PostgreSQL. The image is built and installed on a small Kubernetes cluster, and the API there must fail to reach the internet.

## Limits

This is an independent project. No company uses it. It has been run with Ollama; vLLM and SGLang offer the same API and are prepared in `compose.yaml`, but not tested here. It reads plain text and Markdown, no PDF.
More in [the design notes](docs/DESIGN.md#limits), with the reasons behind the decisions.

## Code

| | |
| --- | --- |
| `contract.py` | everything that may cross the border |
| `node/` | the client's site: API, storage, uplink |
| `control/` | the control plane |
| `agents/` | the two engines and what they share |
| `search.py`, `embed.py` | search |
| `llm.py` | connection to the model server |
| `evaluate.py` | the measurements |

MIT License.

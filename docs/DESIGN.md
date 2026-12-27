# Design

## The parts

```mermaid
flowchart LR
  subgraph client["Client's own network"]
    app["Programs<br/>(OpenAI libraries)"] --> api["API<br/>keys, budgets, agents"]
    api --> model["Model server<br/>vLLM, SGLang or Ollama"]
    api --> qdrant[("Qdrant<br/>one collection per workspace")]
    api --> pg[("PostgreSQL<br/>keys, use, settings")]
    pg --- up["Uplink<br/>the only part allowed out"]
  end
  up -- "counts and states" --> control["Control plane<br/>clients, sites, settings"]
  control -. "signed settings,<br/>as the answer to that call" .-> up
```

A **tenant** is a client company. It has one or more **sites**, each a full installation in the client's network. Inside a site, a
**workspace** is a team with its own keys, documents and daily token budget.

## The border

| Decision | Reason |
| --- | --- |
| The site always makes the call | The client opens no port. The control plane has no address of a site and no code to call one |
| Everything that crosses is defined in one file, `contract.py` | A security reviewer can read it in ten minutes. Unknown fields are refused on both sides |
| No field that goes up can hold free text | Not "we filter content out" but "there is nowhere to put it". A test walks through the schema and fails if someone adds an open text field |
| Error details stay at the site | Messages of libraries often quote their input. Only a code from a fixed list leaves |
| The uplink is its own process | A firewall rule can then keep the API, which sees the content, off the internet completely |
| Settings are signed, for one site, and only a higher version is accepted | Somebody who takes over the connection can neither change settings nor bring back old ones |
| The one-time token contains the fingerprint of the signing key | The very first contact is protected too |

What does leave: the model names from the settings, and per five minutes the number of requests, tokens, refusals, invented citations, failures
by type, and how many answers took how long. `enclave uplink --preview` prints the exact bytes. These numbers still say something, for example when people work.
A site can be run without an uplink.

**Lost connections.** Use is first written to the site's database, then closed into numbered reports. A report is sent until the control plane confirms its
number, and the control plane stores each number once. So a cut before or after the arrival neither loses nor doubles anything. Without the control plane, a site works on
with its last settings.

## Agents

Both engines implement the same `run()` and share everything that touches models, tools and documents (`agents/base.py`). They differ only in who decides the next step.

| | Loop | LangGraph |
| --- | --- | --- |
| Own code | about 30 lines | about 75 lines |
| Good for | the search-and-answer agent of today; easy to debug | flows with branches, pauses for approval or saved state |

The same tests run against both. For today's agent the loop is enough, so it is the default. The graph is there because approval steps are the obvious next feature.

- **Search comes first.** The site searches with the user's question before the model speaks, as small models often answer without searching. The model can search again.
- **The last step has no tools**, so a model that keeps searching has to answer.
- **A check before the answer.** Asked for an answer, a model tends to answer a neighbouring question instead of saying that there is none. Asked only "do the passages hold the answer, YES or NO?", the same model
  notices most of these cases. The price: some good questions are refused too, and the model cannot search a second time after a NO. So it is off by default, for sites where a wrong answer is worse than none.
  It is skipped when the caller brings own tools. [How it was chosen](../results/README.md#how-the-check-was-chosen).
- **Citations are checked.** The model cites passages by number. Numbers that do not exist are reported as invented. This proves that the passage exists, not that it supports the sentence.
- **Refusing is part of the job.** There is one fixed sentence for "not in the documents", so refusals can be counted.
- **Documents are untrusted.** The model is told not to follow instructions in passages, which is not a guarantee. The real protection is that the agent's only tool reads the workspace of the caller.

## Search

1. BM25 over words, as sparse vectors in Qdrant: finds codes, names and numbers.
2. `bge-small-en-v1.5` over meaning: finds other wordings.
3. Reciprocal rank fusion. It uses ranks only, as the two scores have different scales.
4. A cross-encoder reads the question with each of the best 30 passages and sets the final order.

All of it runs on the CPU, so the graphics card is free for the language model. Each workspace has its own collection. A filter on a shared collection would scale to more workspaces, but one
forgotten filter would mix clients' teams.

## Limits

- Only text and Markdown can be added, no PDF.
- The search models are English. A multilingual model is a one-line change, but would have to be measured again.
- The limit on parallel requests counts per API process, not per site. A daily budget can be overrun by requests that are already running, and answers that are cut off count zero tokens.
- If two API processes replace the same document in the same second, passages of both versions can stay until the next change.
- One operator token for the control plane: no user accounts and no log of who changed what.
- Tested with Ollama. vLLM and SGLang offer the same API and are set up in `compose.yaml`, but have not been run with this code.

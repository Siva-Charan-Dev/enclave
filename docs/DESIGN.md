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

**The ledger.** Before the uplink sends anything, it writes the exact bytes into the site's ledger. If that fails, nothing is sent. The hash of each entry covers the entry before it, so `enclave ledger --check`
finds a changed or missing one. Somebody with full access could rewrite the whole ledger. So each message also carries the hash of the ledger so far, and the control plane keeps the last one:
`--check --seen HASH` finds a rewritten ledger too. The access key in the header of a call is not written down.

## Rollouts

One wrong setting can break every client at once. So a change goes out in waves, by default to 10%, 50% and then all sites.

| Rule | Reason |
| --- | --- |
| A wave ends only after half an hour with the new settings, with every site healthy and at least 20 requests served | A site nobody uses proves nothing |
| It goes back when the lower end of the 95% interval of a site's failure rate is above 5%, with three failures or more | One failure in five requests may be bad luck, 20 in 100 are not |
| It goes back when a site is down or silent for ten minutes, or a wave takes longer than a day | One lost call does not end a rollout, a dead site does |
| Going back sends the old settings under a new, higher version | Sites refuse lower versions, so nobody can replay old settings. That rule holds for the operator too |
| Only one rollout at a time, and no other changes to its sites | With two changes on the way, nobody could tell which one did the damage |
| No scheduler: every call of a site moves the rollout on | One part less that can fail. The database row is locked, so several copies of the control plane do not act twice |

The interval is looked at again and again, so false alarms are more frequent than 5% suggests. That is the cheap mistake: going back costs only time.

## Agents

Both engines implement the same `run()` and share everything that touches models, tools and documents (`agents/base.py`). They differ only in who decides the next step.

| | Loop | LangGraph |
| --- | --- | --- |
| Own code | about 30 lines | about 75 lines |
| Good for | the search-and-answer agent of today; easy to debug | flows with branches, pauses for approval or saved state |

The same tests run against both. For today's agent the loop is enough, so it is the default. The graph is there because approval steps are an obvious next feature.

- **Search comes first.** The site searches with the user's question before the model speaks, as small models often answer without searching. The model can search again.
- **The last step has no tools**, so a model that keeps searching has to answer.
- **A check before the answer.** Asked for an answer, a model tends to answer a neighbouring question instead of saying that there is none. Asked only "do the passages hold the answer, YES or NO?", the same model
  notices most of these cases. The price: some good questions are refused too, and the model cannot search a second time after a NO. So it is off by default, for sites where a wrong answer is worse than none.
  It is skipped when the caller brings own tools. [How it was chosen](../results/README.md#how-the-check-was-chosen).
- **Citations are checked.** The model cites passages by number. Numbers that do not exist are reported as invented. This proves that the passage exists, not that it supports the sentence.
- **Refusing is part of the job.** There is one fixed sentence for "not in the documents", so refusals can be counted.
- **Documents are untrusted.** Anybody who can place a document can try to give the model orders. There are three layers:
  1. Passages are wrapped in a mark with a random number, and every line is marked as quoted, so a document cannot pretend to end the quote. This helps only as far as the model plays along: [measured](../results/README.md#attacks-through-documents).
  2. Links are taken out of answers unless the client allows the host (`ENCLAVE_LINK_HOSTS`). Without this, a document can make the model add an image whose address holds the question, and the browser of the reader sends it out.
     This is plain code and does not depend on the model. The control plane cannot change the list.
  3. The agent's only tool reads what the caller may read anyway.

## Search

1. BM25 over words, as sparse vectors in Qdrant: finds codes, names and numbers.
2. `bge-small-en-v1.5` over meaning: finds other wordings.
3. Reciprocal rank fusion. It uses ranks only, as the two scores have different scales.
4. A cross-encoder reads the question with each of the best 30 passages and sets the final order.

**Who may read what.** A document can be limited to groups, and a key belongs to groups. The filter is part of both searches, before anything is ranked: a passage the caller may not read is never a candidate, never reaches the
reranker, and never the model. Filtering afterwards would be simpler, but sixty forbidden passages could then push the allowed one out of the results. A passage without any mark is shown to nobody, so a mistake hides
documents instead of revealing them. A program that serves many people sends the groups of the current user in `X-Enclave-Groups`. That can only take rights away from its key.

All of it runs on the CPU, so the graphics card is free for the language model. Each workspace has its own collection. A filter on a shared collection would scale to more workspaces, but one
forgotten filter would mix clients' teams.

## Fitting in

| Part | How | If it is missing |
| --- | --- | --- |
| Sign-in | OpenID Connect: the token of the client's identity provider names the workspace and the groups. Signature, issuer, audience and end are checked, the algorithms are fixed in the code | Provider away: 503, nobody gets in unchecked |
| Documents for other assistants | An MCP server at `/mcp/`, with the same keys and groups as the API | – |
| One limit for all servers | Slots with a lease in Redis, taken by one script, so two servers cannot take the last one together | Redis away: each server counts for itself, as no service would be worse than a looser limit |
| Traces | OpenTelemetry, with the names for generative AI. Spans hold counts and codes, never text; a test looks for that | Off |

All of it is optional, and all of it runs inside the client's network.

## Limits

- Sign-in has been tested with tokens made in the tests, not with a real Keycloak or Entra ID. Word rarity in BM25 is counted over all passages of a workspace, the forbidden ones too.
- A model can still be talked into a wrong answer by a poisoned document. The link filter stops leaks through links, not lies.
- Only text and Markdown can be added, no PDF.
- The search models are English. A multilingual model is a one-line change, but would have to be measured again.
- A daily budget can be overrun by requests that are already running, and answers that are cut off count zero tokens.
- If two API processes replace the same document in the same second, passages of both versions can stay until the next change.
- One operator token for the control plane: no user accounts and no log of who changed what.
- Tested with Ollama, and with vLLM 0.19.1 on one AMD card. The NVIDIA setups of vLLM and SGLang in `compose.yaml` have not been run.

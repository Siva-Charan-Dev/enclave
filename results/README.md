# Measurements

Run on 28 December 2026 on a desktop with an Intel Core Ultra 5 225F and an AMD Radeon RX 9060 XT, with Ollama. The search models ran on the processor.

| File | What |
| --- | --- |
| `scifact.json` | search only: all 300 test questions of SciFact over 5,183 abstracts |
| `squad.json` | SQuAD 2.0 (development set, 1,204 paragraphs): search with 500 questions, and answers to 300 questions with both engines, before the check existed |
| `squad-tuning.jsonl` | the 160 questions used to choose the check |
| `squad-check.json` | the final measurement: 400 questions that were used for nothing before, with and without the check |
| `squad-*.jsonl` | every single answer, by the id of its question |

Ranges are 95% intervals from drawing the questions again with replacement.

## How the check was chosen

Measured with `qwen3.5:9b` on the 160 tuning questions, half of them without an answer in the documents.

| Idea | Lets answerable questions through | Stops the others | Extra seconds |
| --- | --- | --- | --- |
| Ask for YES or NO | 84% | 91% | 0.7 |
| Ask for the exact words in the passage | 99% | 50% | 0.7 |
| Compare the details in a sentence first, then YES or NO | 89% | 88% | 1.6 |
| Write an answer, then check it | 85% | 90% | 3.0 |

Three ideas are about equally good on average, so the fastest one was built in.

## What to keep in mind

- An answer counts as right if it contains one of the accepted texts, after removing punctuation and articles. Correct answers in other words count as wrong ("February 10, 1763" for "10 February 1763").
- The questions without an answer in SQuAD were written as traps: they look as if the paragraph answers them. Everyday questions about missing topics are easier to refuse.
- They were written against one paragraph. A few may be answered elsewhere in the collection.
- SQuAD comes from Wikipedia, which the models know. Part of the right answers may not need the search.

Data: SQuAD 2.0 by Rajpurkar, Jia and Liang (CC BY-SA 4.0), and SciFact by Wadden et al. in the version of BEIR.

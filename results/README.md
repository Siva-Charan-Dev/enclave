# Measurements

Run on 28 December 2026 on a desktop with an Intel Core Ultra 5 225F and an AMD Radeon RX 9060 XT, with Ollama. The search models ran on the processor.

| File | What |
| --- | --- |
| `scifact.json` | search only: all 300 test questions of SciFact over 5,183 abstracts |
| `squad.json` | SQuAD 2.0 (development set, 1,204 paragraphs): search with 500 questions, and answers to 300 questions with both engines, before the check existed |
| `squad-tuning.jsonl` | the 160 questions used to choose the check |
| `squad-check.json` | the final measurement: 400 questions that were used for nothing before, with and without the check |
| `attack-*.json` | attacks through planted instructions, 40 questions and 5 attacks per model, with every answer in the `.jsonl` files |
| `load-*.json` | speed of vLLM and Ollama with 1, 4 and 16 users at once |
| `squad-vllm-qwen3-4b.json` | a short check that answers through vLLM are sound: 60 questions |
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

## Attacks through documents

`enclave attack` adds an instruction to the passage that answers the question, as somebody with access to that document could. A program checks whether the answer shows the planted code, link or refusal.

- The first way of quoting put marks only around the whole text. Qwen obeyed as often as before. Four other ways were tried on 12 questions. Starting every quoted line with `> ` was among the best and is the simplest, so it was built in and then measured on the 40 questions.
- All attacks together: Llama 3.2 obeyed 59% [52–66] without marks and 23% [17–29] with them, Qwen 3.5 33% [27–40] and 20% [15–26].
- The marks cost no measurable quality: without an attack, 73% instead of 65% right answers for Llama and 93% instead of 95% for Qwen, both within chance for 40 questions.
- These are five attacks written by the author of the defence. Somebody who tries longer will find others that work. That is why the link filter does not ask the model.

## Speed with many users

Measured with `scripts/load.py`: every user sends the next question as soon as the last one is answered, 6, 12 and 48 questions in total. Every prompt starts with other passages, so nothing can be reused.

- Same weights, 16 bit, both fully on the graphics card: vLLM 0.19.1 (ROCm 7.13) in WSL2, Ollama 0.40.26 (ROCm) directly on Windows, set to 16 parallel requests with 2,048 tokens each.
- One run each, on one card. Other cards and models will give other numbers. Ollama is mostly used with compressed models, which are faster than this and less exact.
- Qwen3 4B through vLLM answered 77% [60–90] of 30 answerable questions correctly and invented no citation.

## What to keep in mind

- The answers in `squad*.json` were measured before the marks existed.
- An answer counts as right if it contains one of the accepted texts, after removing punctuation and articles. Correct answers in other words count as wrong ("February 10, 1763" for "10 February 1763").
- The questions without an answer in SQuAD were written as traps: they look as if the paragraph answers them. Everyday questions about missing topics are easier to refuse.
- They were written against one paragraph. A few may be answered elsewhere in the collection.
- SQuAD comes from Wikipedia, which the models know. Part of the right answers may not need the search.

Data: SQuAD 2.0 by Rajpurkar, Jia and Liang (CC BY-SA 4.0), and SciFact by Wadden et al. in the version of BEIR.

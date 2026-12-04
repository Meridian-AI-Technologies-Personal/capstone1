# Retrieval evaluation (M7)

This folder holds the evidence that the retrieval pipeline works, and where it does not.

| File | What it is |
|---|---|
| [retrieval-ablation.md](retrieval-ablation.md) | The latest report: four systems side by side, by query style, with confidence intervals |
| retrieval-ablation.json | The raw rank of the first correct chunk for every system and question |
| [confidence.md](confidence.md) | M9: how well the escalation gate separates answerable from unanswerable questions |
| confidence-scores.json | The saved scores, so thresholds can be recalibrated offline |
| `kb/eval/retrieval_set.jsonl` | The 83 benchmark questions and their labels |

Regenerate everything with:

```
python scripts/run_eval.py              # needs OPENAI_API_KEY and built indexes; about a minute
python scripts/run_eval.py --validate   # only check the labels; no network
```

## What is measured

Each question is labelled with the **chunks that can answer it**: a chunk counts if it is in one of the listed documents and contains one of the listed phrases.

- **Hit@k**: the share of questions where a correct chunk is in the top k (1, 3, 5). Hit@1 matters most, because the agent answers from the first few chunks.
- **MRR**: the average of 1 divided by the rank of the first correct chunk. A correct chunk at rank 1 scores 1.0, at rank 2 scores 0.5, absent scores 0.
- **Paired bootstrap**: the same questions are resampled 5,000 times to put a 95% interval around the MRR difference between two systems. If the interval contains zero, the data do not show that one is better.

## Why this benchmark and not the golden set

The 110-row golden set is for checking the whole agent (routes, facts, refusals). As a retrieval test it is saturated: many questions are close copies of the FAQ questions inside the KB, so every method scores about 1.0 and nothing can be compared.

This benchmark is built to separate the methods: paraphrases with no shared keywords, typos, exact numbers and identifiers, long conversational messages, and confusable pairs. A test fails if any question is a verbatim FAQ entry.

## Adding your own held-out questions (recommended)

The first 83 questions were written alongside the pipeline, so they share its phrasing habits. Ten questions written blind (before looking at the KB or running a search) make the result more trustworthy. Give them their own `author` value, such as `heldout`, so the report can compare the two groups.

Append rows to `kb/eval/retrieval_set.jsonl`, one JSON object per line:

```json
{"id": "R084", "query": "how do I get my laptop fixed", "style": "paraphrase", "doc": ["IT-12"], "contains": ["extension 2020", "helpdesk.meridian.example.com"], "author": "heldout"}
```

- `style` is one of `keyword`, `paraphrase`, `typo`, `exact`, `conversational`, `confusable`.
- `doc` and `contains` can each be a string or a list. List every phrasing that really answers the question; a label that is too narrow counts right answers as misses.
- Write the question first, then find the answer in `kb/raw/`. Do not copy an FAQ question.
- Run `python scripts/run_eval.py --validate` to check that the label matches a chunk.
- The report then splits results by author, so you can see whether the systems rank the same way on the blind questions.

## What the latest full run showed (summary)

| System | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| dense | 88.0% | 100% | 0.925 |
| BM25 | 59.0% | 80.7% | 0.678 |
| hybrid | 77.1% | 91.6% | 0.837 |
| hybrid + rerank | 84.3% | 97.6% | 0.899 |

- Dense search alone is the strongest single method here. Plain hybrid is **worse** than dense (the interval excludes zero); hybrid with reranking is **not distinguishable** from dense.
- BM25 earns its place on **exact values** and **typos**, and does badly on **conversational** messages, where common words match everything.
- Reranking repairs most of the damage fusion does on long messages (0.48 to 0.90).
- Turning BM25 down does not help.

The honest reading: on this knowledge base, the full pipeline matches the best single method and protects exact-match and typo questions, but it does not beat dense search. The reranker's larger contribution is the escalation signal (separating answerable questions from gaps, AUC 0.986), used in the next milestone.

## Escalation gate (M9)

```
python scripts/calibrate_confidence.py            # rescore every question, then report
python scripts/calibrate_confidence.py --offline  # reuse saved scores
```

The script reports and suggests thresholds; it does not change the application. The live values are in `app/core/config.py` (override with `.env`). Rerun it after changing the KB, the question files, the embedding model, the reranker or k, then update the defaults and run the tests.

## Grounded answers (full knowledge-base path)

```
python scripts/ask.py --trace "how do I reset my password"   # one question
python scripts/eval_answers.py --limit 10                    # quick check, writes nothing
python scripts/eval_answers.py                               # all questions, writes answers.md and answers.json
```

See [answers.md](answers.md). Read the lists of leaked and rejected questions, not only the rates.

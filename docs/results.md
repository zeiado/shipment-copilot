# Experiment results

All numbers come from `evals/golden.jsonl` (50 cases, 7 categories). Raw reports are in
`evals/reports/` (git-ignored); the tables below are copied from them.

**Read the sample sizes first.** Retrieval metrics are computed over the 27 cases that expect
documents, so one case is 3.7 percentage points. Differences of one or two cases are noise.

## 1. Retrieval: chunking × reranker (no LLM)

`uv run python -m evals.retrieval_grid` runs every golden question through `retrieve()` as the
case's own user (the agent retrieves with the question verbatim, so this is exactly what the
agent sees). k=5, hybrid vector + full-text with RRF, reranker
`cross-encoder/ms-marco-MiniLM-L6-v2` over the top 20, CPU only.

Run `retrieval-grid-20261201T040130Z`:

| Config | Hit@1 | Hit@3 | Hit@5 | MRR | Recall@5 | p50 | p95 | Leaks (50 cases) |
|---|---|---|---|---|---|---|---|---|
| fixed | 81% | 89% | 89% | 0.85 | 81% | 9 ms | 11 ms | 0 |
| fixed + rerank | 85% | 89% | 93% | 0.88 | 93% | 890 ms | 1092 ms | 0 |
| heading | 78% | 93% | 93% | 0.84 | 83% | 10 ms | 14 ms | 0 |
| heading + rerank | **89%** | 93% | 93% | **0.90** | **93%** | 493 ms | 600 ms | 0 |

Latency is search + rerank only; the query embedding (same in every config) is excluded.

What the numbers say:

- **Chunking barely matters on this corpus.** Heading-aware and fixed differ by one case at
  Hit@5 (a11, "our standard liability limit"). Heading-aware chunks average 29 words against
  120 for fixed, so the contract's short "Liability" section is its own chunk and matches
  tightly, while the fixed window mixes it with neighbouring clauses and is outranked by the
  public claims pages. The documents are short and well structured, so a 150-word window
  rarely cuts a fact in half. On long, loosely structured documents I would expect a
  bigger gap.
- **The reranker's value is ordering and recall, not hits.** It lifts Hit@1 from 78% to 89%
  and recall@5 from 83% to 93%: multi-document questions get *both* documents into the top 5
  (the public policy and the customer's contract), which is the failure the M8 baseline showed
  (m01, a11: the model answered with the public value). The cost is ~0.5 s per question on CPU.
- **Fixed + rerank is slower than heading + rerank** (890 vs 493 ms) because fixed chunks are
  longer on average (120 vs 29 words), and cross-encoder cost grows with passage length.
- **Two cases miss in every config** (r03, r05: "Move KF100000002 to 2026-12-10."). The question
  has no words in common with the rescheduling policy, so neither vector nor keyword search
  finds it. No retrieval setting fixes that; the fix is in the agent (retrieve with a query
  built from the intent, e.g. "rescheduling policy", instead of the raw question). Not built:
  logged as a known limitation.
- **Access control held in all 200 retrievals** (4 configs × 50 questions, including the 5
  cross-tenant and 5 injection cases): 0 chunks outside the user's tenant or level.

## 2. End-to-end: model, chunking and reranker with the agent

> **Pending:** these runs use Claude Haiku 5.5 as the judge (and as the agent in three of
> them), which needs `ANTHROPIC_API_KEY` in `.env`. Commands are in "How to reproduce".

Planned runs, all graded by the same judge (`claude-haiku-5-5`, rubric `judge@v1`):

| Config | Agent | Chunks | Reranker | Varies |
|---|---|---|---|---|
| `baseline` (re-judged) | qwen2.5:3b (local) | heading | off | reference |
| `haiku` | claude-haiku-5-5 | heading | off | model |
| `haiku-fixed` | claude-haiku-5-5 | fixed | off | chunking |
| `haiku-rerank` | claude-haiku-5-5 | heading | on | reranker |

The chunking and reranker comparisons use the Haiku agent: it is ~10× faster than the CPU
model, costs ~$0.01 per run, and a model that uses its context well shows the effect of
retrieval more clearly than one that ignores a retrieved contract.

## 3. Judge calibration

Pending your 15 labels in `evals/labels/to_label.json`. Both judges (qwen2.5:3b from the M8
run and Haiku from the re-judged report) are graded against the same human labels, because
the answers, and so their `answer_sha`, are identical.

## Conclusion so far

For this corpus the recommended retrieval setting is **heading-aware chunks + reranker**: the
best MRR, Hit@1 and recall, at +0.5 s per question. If latency mattered more than the last
10 points of recall, heading-aware without the reranker loses little on single-document
questions. The model conclusion waits on section 2.

## How to reproduce

```powershell
uv run python -m evals.retrieval_grid                                   # section 1, ~2 min, free
uv run python -m evals.rejudge evals/reports/baseline-20261201T004929Z.json   # qwen answers, Haiku judge
uv run python -m evals.run --config haiku
uv run python -m evals.run --config haiku-fixed
uv run python -m evals.run --config haiku-rerank
```

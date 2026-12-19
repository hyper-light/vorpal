# Committed eval results

Raw results behind the README's measured tables, so a number can be checked without
re-running it and a later run can be diffed against it. Each file names the command that
produced it; the README and `docs/wip/BENCHMARKS.md` say when and on what.

## `searcheval/`

Per-query output of `cargo xtask searcheval --json`: every labelled query's rank, NDCG@10,
MRR and recall@5, the per-class and overall means, the labels the indexer is known to miss
(`unindexed` in `xtask/labels/*.json`, scored as misses), and `tier_record` (the tier the
warm built, the learned weights' hash, and the BM25 verdict with its 512-probe tally).
Rankings are deterministic, so a file changes only when the code, the labels, or the corpus
does.

- `readme/<corpus>-<tier>.json`: the README's "Is search any good?" table, refreshed on
  2026-12-18 on **v0.12.1** (`fc361f6` — 31-grammar static data-table exclusion,
  Ruby/multi-language outline & mixin inheritance, `sketch.bin` v10 body-identifier +
  file-header inheritance, `postings.bin` v11 with logarithmic `rare_df_cap` +
  starvation-gated soft-disjunction fallback, unit-normalized retrofitted learned rows
  `identity-unit` + untruncated learned rerank + unified live query prep, and checkout-path
  invariance): four files per corpus (`default`, `learned`, `learned-f16` scored with
  `VORPAL_DENSE_CHANNEL=off`, and `learned-f16-dense` with the warm-filled dense channel
  enabled). `semantic-f16` and `semantic-f32` pack into the same zero-copy mmap Int8 weight
  cache (`model.vorpal.q8.<isa>.bin`) and rank identically, so separate `*-learned-f32.json`
  duplicates are not kept. Corpora: Linux at `1590cf032971`, CPython at `b86a41cbf631`,
  Rails at `72fd525d9c01`, and this repository at `fc361f6`.
- `ci-cpython-default.json`: the CI gate's expected result (`evals/searcheval_ci.sh`), CPython
  at `b86a41cbf63` from a shallow clone on the default tier. CI fails when an overall metric
  falls below it; a change that moves the numbers re-measures it with
  `evals/searcheval_ci.sh <dir> --write` and commits it with the change. It is measured on a
  shallow clone, as CI is, so it can differ from the README's CPython row (full history).

## `agent-e2e/<date>/`

`python3 evals/mcp_agent_e2e.py`: `results.json` holds one row per run (model, arm,
question, turns, token classes, billed cost, wall, the 1-minute load average, tool calls,
shell commands, refused calls, the answer and its grade against the question's key);
`summary.json` holds the per-question cells (`cells`) and the per-shape pools the README's
table reports (`pooled`). Machine paths are sanitized (`~` for the home directory, and
`<bench>` for scratch directories in `2026-11-26/`). The per-run stream-json transcripts
are not committed (tens of MB); `--regrade` re-derives the grades and shell fields from
them.

- `2026-12-18/`: current README table (**v0.12.0**, `fc1fe41`), 240 interleaved runs on
  Claude Code 2.1.352 (Opus 5.5 + Sonnet 5.5, 5 runs/cell). Carries `summary.json` (exact
  48-cell + 12-pool summary schema) and sanitized `runs.log` (all 240 individual run lines
  and summary tables; raw per-turn `results.json` was not retained after disk reclaim).
- `2026-11-28/`: previous README table (**v0.11.0**, `25cb957`), 240 interleaved runs on
  Claude Code 2.1.332 (Opus 5.5 + Sonnet 5.5, 5 runs/cell).
- `2026-11-26/`: earlier README table (v0.10.2, `4ec6804`), 240 runs on Claude Code
  2.1.332.

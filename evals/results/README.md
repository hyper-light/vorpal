# Committed eval results

Raw results behind the README's measured tables, so a number can be checked without
re-running it and a later run can be diffed against it. Each file names the command that
produced it; the README and `docs/wip/BENCHMARKS.md` say when and on what.

## `searcheval/`

Per-query output of `cargo xtask searcheval --json`: every labelled query's rank, NDCG@10,
MRR and recall@5, the per-class and overall means, and the labels the indexer is known to
miss (`unindexed` in `xtask/labels/*.json`, scored as misses). Rankings are deterministic,
so a file changes only when the code, the labels or the corpus does: rebuilding and
re-scoring the default and learned tiers of CPython and this repo from scratch reproduced
these files exactly. Two builds did not: the table run's kernel learned and learned + f16
tiers. Their files here are rebuilds that agree with every later build of the kernel's
learned model (`docs/wip/BENCHMARKS.md`, 2026-11-25 and 26). Files written since
2026-11-26 also carry `tier_record`: the tier the warm built, the learned weights' hash, and
the BM25 verdict with its probe tally. The other `readme/` files come from the table run and
predate that field; `docs/wip/BENCHMARKS.md` lists their tallies.

- `readme/<corpus>-<tier>.json`: the README's "Is search any good?" table, from
  `python3 evals/readme_bench.py <vorpal> <out> --phases quality` (each tier built fresh,
  warmed with `__warm-ann --dense-budget-timeout 10m --text-index`, scored with
  `VORPAL_DENSE_CHANNEL=off`). Corpora: Linux at `1590cf032971`, CPython at `b86a41cbf63`,
  and this repository at the commit the run names.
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
table reports (`pooled`). Machine paths are replaced: `<bench>` is the run's scratch
directory (binary, indexes, the repo checkout at `4ec6804`) and `~` the home directory. The
per-run stream-json transcripts are not committed (tens of MB); `--regrade` re-derives the
grades and shell fields from them.

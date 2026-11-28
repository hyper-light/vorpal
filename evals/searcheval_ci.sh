#!/usr/bin/env bash
# Search-quality regression gate: the graded CPython labels against a fresh default-tier
# index of CPython at its pinned commit, compared with the committed result.
#
#   evals/searcheval_ci.sh <scratch-dir> [--write]
#
# Without --write it fails when an overall metric (NDCG@10, MRR, recall@5) falls below
# evals/results/searcheval/ci-cpython-default.json. With --write it re-measures that file
# instead; commit it with the change that moved the numbers. The clone is shallow (as in CI),
# so the index carries no co-change history; the committed file is measured the same way.
# Index and warm match evals/readme_bench.py's `tiers` and `quality` phases: `vorpal index`,
# then `__warm-ann` with a 10-minute dense cap and the text tier (the daemon's warm builds
# it, and search's body list needs it), then searcheval with VORPAL_DENSE_CHANNEL=off.
set -euo pipefail

SHA=b86a41cbf631c959d274ad6180cf0a0ac6f6e180  # python/cpython, the labels' pin (xtask/labels/cpython.evidence.md)
WORK=${1:?usage: evals/searcheval_ci.sh <scratch-dir> [--write]}
WRITE=${2:-}
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXPECTED="$REPO/evals/results/searcheval/ci-cpython-default.json"

mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
SRC="$WORK/cpython"
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$SHA" ]; then
  rm -rf "$SRC" && mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin https://github.com/python/cpython.git
  git -C "$SRC" fetch -q --depth 1 origin "$SHA"
  git -C "$SRC" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi

cd "$REPO"
# Two invocations, not one: a single `cargo build -p vorpal -p xtask` unifies xtask's
# `bench-internals` feature of vorpal-index into the vorpal binary (resolver 2 unifies
# features across the packages of one build), so the gate would index and warm with a binary
# users never get, and leave it at target/release/vorpal for whatever runs next.
cargo build --release -q -p vorpal
cargo build --release -q -p xtask
TARGET=${CARGO_TARGET_DIR:-$REPO/target}

INDEX="$WORK/cpython-index"
rm -rf "$INDEX"
"$TARGET/release/vorpal" index "$SRC" --out "$INDEX"
"$TARGET/release/vorpal" __warm-ann "$INDEX" --dense-budget-timeout 10m --text-index

if [ "$WRITE" = "--write" ]; then
  mkdir -p "$(dirname "$EXPECTED")"
  VORPAL_DENSE_CHANNEL=off "$TARGET/release/xtask" searcheval "$INDEX" xtask/labels/cpython.json \
    --root "$SRC" --json "$EXPECTED"
else
  VORPAL_DENSE_CHANNEL=off "$TARGET/release/xtask" searcheval "$INDEX" xtask/labels/cpython.json \
    --root "$SRC" --json "$WORK/cpython-default.json" --expect "$EXPECTED"
fi

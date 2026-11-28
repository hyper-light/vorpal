# Embedder and retrieval improvements: candidates

Status: proposals only. Nothing here is built or measured. Each item names the code it
changes and what would have to be shown before it is kept. Written 2026-11-26 from a
read of `crates/ann/src`, `docs/wip/SEMANTIC_TIER.md`, `docs/wip/ENCODER_RESEARCH.md`
and the committed results in `evals/results/searcheval/readme/`.

The older comparison against ast-grep is in [`wip/IMPROVEMENTS.md`](./wip/IMPROVEMENTS.md).

## The numbers these respond to

From `evals/results/searcheval/readme/*.json` (NDCG@10):

| Query class | cpython | kernel | this repo |
|---|---|---|---|
| Paraphrase, every tier | 0.0 | 0.0 to 0.01 | 0.0 |
| Descriptive, default to best tier | 0.08 to 0.20 | 0.07 to 0.06 | 0.15 to 0.17 |
| Conjunctive, default to learned | 0.12 to 0.18 | 0.709 to 0.395 | 0.26 to 0.56 |
| Exact, default | 0.94 | 0.89 | 0.99 |

Two readings follow, both inferences and not yet tested:

- Paraphrase is zero even with the vendored encoder, so the gap is probably the indexed
  surface (name, signature, basename: about 10 tokens and no behaviour), not the model.
- The learned tier lowers kernel conjunctive queries, so dense fusion can hurt at scale.

## Constraints every item keeps

- Nothing is shipped or downloaded. A pre-trained prior table was proposed and rejected.
- Results stay bit-identical at any thread count: fixed-order reductions, seeded
  randomness only, no FMA in float reductions.
- No tuned constants: values come from the corpus, a closed form, or a cited source.

## A. Factorization (`learned/rsvd.rs`, `learned/cooc.rs`, `learned/pip.rs`)

1. **CholeskyQR2 in place of modified Gram–Schmidt.** MGS orthonormalizes one column at a
   time, so an n × 266 block is 266 dependent passes. CholeskyQR2 is two Gram products
   (`block_gram` already computes these in fixed order) and a small Cholesky. Keep if:
   `‖QᵀQ − I‖` stays within the current bound and the factor step is faster at kernel scale.
2. **Block Krylov in place of two power iterations.** Keep the whole Krylov block
   (Musco and Musco, NeurIPS 2015) for the same number of matrix applications. The gain
   is on eigenvalues near the cut, which the PIP criterion reads to choose the dimension.
   Keep if: subspace angle against the dense reference improves at equal matrix applications.
3. **Noise estimate without a second count matrix.** PIP needs two half-corpus matrices.
   Under Poisson counts, splitting each aggregated count `c` into a seeded Binomial(c, ½)
   gives two independent halves from the one merged stream. The delta method gives each
   PMI entry a variance of about `1/c`, which is closed form. Keep if: the chosen
   dimension matches the current half-split choice on the three eval corpora.
4. **Fold subword grams in instead of counting them.** Gram fan-out drives events to about
   10 GB at kernel scale. Factor the word-by-word matrix only and set each gram vector to
   the probability-weighted mean of its words' vectors. This changes the model. Keep if:
   no query class regresses and warm time drops.
5. **Discount rare-pair PMI.** Multiply by `c/(c+1) · m/(m+1)`, with `m` the smaller
   marginal (Pantel and Lin, 2002). Keep if: no query class regresses.
6. **Radix-sort the pair events** (`learned/spill.rs`). Pack `(u32, u32)` into a `u64` and
   sort by least-significant digit. Keep if: output is byte-equal and the count phase is faster.

## B. Retrofit (`retrofit.rs`)

7. **Chebyshev acceleration of the Jacobi sweeps.** The system is symmetric positive
   definite and its spectrum bounds follow from the diagonal dominance the module already
   proves. Chebyshev iteration needs no inner products, so thread-count invariance is
   kept. Keep if: Ψ reaches the same value in fewer sweeps.

## C. Storage and scan (`qmatrix.rs`, `scan.rs`, `vamana.rs`, `learned/pool.rs`)

8. **Rotate into the eigenbasis already computed.** uSIF builds the d × d Gram of the
   document vectors for its component removal. Its eigenvectors are a free PCA rotation
   that concentrates energy in the leading dimensions. Items 9 and 10 depend on it.
9. **Exact early abandon.** After the rotation, take the dot over the first m dimensions
   and bound the remainder with stored suffix norms (Cauchy–Schwarz). Rows that cannot
   reach the current top-k stop early. Keep if: the top-k set is identical and the scan
   is faster.
10. **Spectrum-aware bit allocation.** With variance per dimension known, reverse
    water-filling gives bits per dimension in closed form: 8 in front, fewer in the tail.
    Keep if: fused NDCG@10 stays at or above 99% of f32, the existing storage gate.
11. **Coarse-to-fine scan.** Scan the leading dimensions in int8, then rescore survivors
    at full width. Subsumed by item 9 if the exact bound prunes enough.

## D. Ranking and fusion

12. **Hubness correction from the Vamana graph.** Store each row's mean similarity to its
    graph neighbours and subtract it at query time (the CSLS idea). A candidate cause of
    the kernel conjunctive drop. Keep if: kernel conjunctive recovers and no class regresses.
13. **Gate the dense channel per corpus with self-made probes.** BM25 is already gated by
    512 probes. Generate paraphrase probes by holding out each doc-comment sentence and
    asking for its definition, then set fusion weights per query class from them.

## E. Indexed surface

14. **A behaviour sketch per definition.** Add about 20 structural tokens from the syntax
    tree: callee names, string and error literals, the first doc-comment sentence, and
    what the definition returns or raises. The item most likely to move paraphrase off zero.
15. **Commit messages as parallel text.** History is already read for `changes_with`. Each
    commit pairs English words with the definitions it touched. Factor that
    word-by-definition matrix alongside the co-occurrence matrix so English words land in
    the same space as identifiers.
16. **Sparse expansion through the graph.** Add weighted terms from callers, tests and
    enclosing types to each definition's postings. Sparse expansion keeps exact matching.

## F. Encoder cost (`encoder/`)

17. **Encode representatives, retrofit the rest.** Run the encoder only on near-clone
    medoids and high in-degree nodes, and let the convex retrofit pull every other vector
    toward its encoded neighbours. Full coverage inside a fixed budget.
18. **Distil the encoder into the static table at warm time.** Encode each distinct
    subword once and store it. `ENCODER_RESEARCH.md` estimates about 40 seconds at 1 TFLOPS.
19. **Warm where people search.** Embed a query's candidate neighbourhood on demand and
    persist it.
20. **Make the 547 MB encoder optional at install.**

## Suggested order

- First, pure speed with unchanged results: 1, 7, 9.
- Then under the eval: 12, 4, 14, 13.
- The rest as the eval points to them.

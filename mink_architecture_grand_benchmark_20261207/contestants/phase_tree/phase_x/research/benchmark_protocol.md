# Phase X Standardized Experimental & Statistical Protocol (`benchmark_protocol.md`)

**Objective:** Enforce strictly fair, matched, leak-free, seed-transparent comparisons across `GQA+RoPE`, `PRAXIS-V1`, frozen `PRAXIS-V2`, and Phase X candidates (`PRAXIS-V3`).

---

## 1. Non-Negotiable Fairness & Comparison Rules

1. **Identical Token Streams:** All models evaluated on any task receive identical training sequences, batch order, sequence lengths, and evaluation batches per seed.
2. **Matched Parameter Budgets (`<= 0.5%` relative diff):** Every scale (`~38K` tiny reasoning, `~177K` / `~627K` / `~2.7M` / `~4.6M` LM, `41M` pilot, `313M` target) matches total trainable parameters against `GQA+RoPE` within `<= 0.5%` (except explicit parameter-tradeoff ablations, which report parameter deltas prominently).
3. **Strict Train / Dev / Holdout Separation:**
   - **Stage 1 (Development):** Seeds `0, 1, 2` (`eval seed offset = 900_000 + seed`).
   - **Stage 2 (Confirmation):** **10 independent seeds** (`10..19`, `eval seed offset = 910_000 + seed`) for leading candidates and baselines (`GQA`, `PRAXIS-V1`, `PRAXIS-V2`).
   - **Stage 3 (Private Held-Out Test):** Held-out evaluation generator seed (`999_999`) used **once** after all hyperparameters/gates are frozen; never tuned against.
4. **Statistical Reporting:** Every benchmark reports `mean`, `std`, `min_seed`, `max_seed`, per-seed metrics, `95%` Wilson confidence interval on exact token/sequence accuracy (using total evaluated queries $N$), `tokens_seen`, `est_gflops`, and `wall_clock_s`.
5. **Dual Reporting Requirement:**
   - Report **equal-step / equal-token** AND **equal-compute (FLOP- & time-matched)** results.
   - Report **answer-only terminal supervision** independently from any auxiliary/intermediate-hop curriculum experiments.

---

## 2. Upgraded Leak-Free Phase X Benchmark Suite Specifications

1. **Phase X-C Distractor & Interference Suite (`distractor_suite`):**
   - **Track A (`phase9_compat`):** Exact Phase IX `unique_associative` parameters (`records=4..6, distractors=20,32,64,96,128`) for direct historical continuity.
   - **Track B (`adversarial_decoy` — NEW):** Separately controls `decoy_records` (`(k', v', SEP)` false candidate bindings!), `inert_distance` (filler tokens), **randomized position of target record** (including earliest slot `0` and random mid-sequence!), and **high-similarity / collinear-embedding perturbations**. Independently verified by exact Python oracle solver.
2. **Phase X-D Long Associative Retrieval (`long_assoc_suite`):**
   - Write-to-query distances **`16, 32, 64, 128, 256, 512` (and `1024` length extrapolation)** under **answer-only supervision**.
   - Disjoint evaluation keys/values & randomized target index inside sequence prefix so distance cannot be cheated by fixed index `0`.
3. **Phase X-E Cold Compositional Multi-Hop Suite (`multihop_suite`):**
   - `1-hop`, **strict `2-hop` (`A -> B, B -> C`)**, **strict `3-hop` (`A -> B, B -> C, C -> D`)**, **fixed `conditional` (strictly disjoint `vals_a` vs `vals_b`)**, and **de-shortcutted `temporal_override` (random target key + mix of updated vs un-updated queries)**!
   - Reference Python oracle solver verifies on 100% of batches that intermediate hops are strictly required and final answer cannot be inferred from fewer hops or fixed positions.
4. **Phase X-H Technical Language Modeling (`mink_lm_suite`):**
   - Read-only `ByteBPETokenizer` (`v512`), permissive non-GPL local corpus (`249,859` train tokens across Go/JS/Py/CLI, `20%` contiguous held-out ID validation, `149,361` completely unseen Rust OOD tokens).
   - Evaluates `T=64`, `128`, `256`, `512` across `180K`, `500K`, and `2.7M` parameter scales.

# MINK Architecture Grand Benchmark — Final Report

## Part 1 — Executive verdict

**No overall winner can be declared from this campaign.** The requested five-way, parameter-matched, from-scratch competition has insufficient valid evidence. Mamba-2 and RetNet were unavailable as authoritative implementations, the execution environment is CPU-only (`torch 2.14.0+cpu`, no CUDA/HIP device), no common authorized five-contestant data manifest was available, and no 41M/313M five-way training runs were completed. Assigning capability, efficiency, reliability, composite, or Pareto ranks would fabricate observations.

The only completed evidence is implementation-level validation: 28 shared frozen baseline tests, 16 PRAXIS-V2 tests, and 5 PRAXIS-V3 tests all passed. These establish limited causal/streaming/numerical properties of the frozen local code. They do **not** establish that either PRAXIS version beats GQA, Mamba-2, or RetNet.

## Part 2 — Contestant registry

The frozen sources, SHA-256 hashes, configs, and production baseline are in `contestant_manifest.json`, `architecture_hashes.json`, and `configuration_manifest.json`. Production HEAD was `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` and its pre-existing dirty state was recorded verbatim; it was not modified.

| Contestant | Campaign status |
|---|---|
| PRAXIS-V2 | Frozen source available; correctness coverage passed |
| PRAXIS-V3 | Frozen source available; correctness/streaming coverage passed |
| GQA Transformer | Frozen comparator source available; shared baseline coverage passed |
| Mamba-2 | NOT RUN — IMPLEMENTATION UNAVAILABLE |
| RetNet | NOT RUN — IMPLEMENTATION UNAVAILABLE |

## Part 3 — Grand leaderboard

No leaderboard is published. Every Capability, Efficiency, Reliability, and Overall score is **NOT SCORED** because the predeclared validity requirements were not met.

## Part 4 — Completed benchmark evidence

| Evidence | Outcome |
|---|---:|
| Frozen shared PRAXIS/GQA baseline test suite | 28 passed |
| Frozen PRAXIS-V2 Phase IX suite | 16 passed |
| Frozen PRAXIS-V3 and Phase X.1 streaming suite | 5 passed |
| Fresh historical Phase IX distractor reproduction | INCONCLUSIVE: partial, two-seed run was preserved but interrupted before predeclared completion |

The passed checks cover adversarial future-token perturbations, streaming chunk parity, KRAM equivalence/gradients, finite/bounded gate behavior, parameter matching checks, selected learning gates, state reset/serialization, checkpoint parity, and CPU BF16 stability as defined by the frozen tests. Their detailed logs are under `logs/`.

## Parts 5–12 — Required direct comparisons and performance

PRAXIS-V2 vs GQA, PRAXIS-V3 vs GQA, PRAXIS-V2 vs PRAXIS-V3, and comparisons with Mamba-2/RetNet: **NOT SCORED**. No valid common-token, common-seed, parameter-matched training results exist. Language modeling, retrieval, long-context, reasoning, programming, technical-domain, inference, training throughput, and memory leaderboards are likewise **NOT RUN / NOT SCORED**. CPU and GPU timings were not mixed; no GPU exists in the detected environment.

## Part 13 — Statistical confidence

No confidence intervals, effect sizes, corrected comparisons, or aggregate indices are reported because there are no completed primary five-seed capability experiments. The preserved partial historical reproduction uses only two seeds and is explicitly excluded from scoring.

## Part 14 — Failures and unavailable tests

1. Mamba-2: NOT RUN — authoritative implementation/package absent.
2. RetNet: NOT RUN — authoritative implementation/package absent.
3. GPU benchmarks and target-scale GPU training: NOT RUN — HARDWARE; PyTorch reports no CUDA/HIP device.
4. Full 41M/313M campaign: NOT RUN — hardware and missing contestants.
5. All common-data language/capability suites: NOT RUN — no authorized common manifest was supplied.
6. Historical distractor reproduction: INCONCLUSIVE — partial execution, two seeds, interrupted before the full script completed; its raw log remains preserved.

## Part 15 — Final architectural verdict

1–9. Highest capability, efficiency, reliability, long-context, retrieval, technical LM, programming, multi-hop, and quality-to-compute winner: **no defensible finding**.
10–13. Whether either PRAXIS version outperforms GQA, Mamba-2, or RetNet: **not established**.
14. Next training-campaign leader: **no selection is justified by this campaign**.

This inconclusive verdict is required by the benchmark's own decision rules: there is insufficient evidence for a five-architecture competitive claim.

## Integrity verification

End-of-campaign verification is recorded in `integrity/final_integrity.json`. The production HEAD remains `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc`; its pre-existing dirty worktree was preserved. SHA-256 parity passed for the frozen PRAXIS-V2, PRAXIS-V3, and GQA source files against their isolated benchmark copies.

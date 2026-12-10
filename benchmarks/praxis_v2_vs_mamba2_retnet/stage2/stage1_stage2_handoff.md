# Stage 1 → Stage 2 Handoff

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet  
**Date:** 2026-12-10  
**Stage 1 branch:** `architecture_network_files` @ `90a8e90`  
**Stage 2 branch:** `stage2_fair_comparison` (created from `90a8e90`)

This document records what carries forward from Stage 1 and what changes in Stage 2.

---

## What carries forward (frozen, unmodified)

### PRAXIS v2 (exact contestant)
- Source: `D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py`
- Defines `PRAXISV2Model`, `PRAXISV2Config`.
- Imports frozen Anchor/KRAM primitives from the adjacent research tree.
- Hash: `F2F88BDED4DA5DB4DA8608D707181BEE507B1F03DBBF66CD1340B48367977951`.
- **Never modified.** Stage 2 builds external adapters only.

### Mamba-2 (official upstream reference)
- `upstream/mamba` @ `e9594ce1c732d97440f0332fdc43170a2294dbfa` (Apache-2.0).
- `mamba_ssm/modules/mamba2_simple.py`, `mamba_ssm/modules/ssd_minimal.py`.
- Hashes match Stage 1 manifest. **Never modified.**

### RetNet (official upstream reference)
- `upstream/torchscale` @ `4d1e0e82e5adf86dd424f1463192635b73fc8efc` (MIT).
- `torchscale/component/multiscale_retention.py`, `torchscale/architecture/retnet.py`.
- Hashes match Stage 1 manifest. **Never modified.**

### Stage 1 correctness results (22 PASS, 0 FAIL, 1 UNSUPPORTED)
All preserved under `benchmarks/praxis_v2_vs_mamba2_retnet/raw_results/correctness/`. Not rewritten, not overwritten.

Stage 1 parameter counts (unmatched):
- PRAXIS v2: 3,056 (complete model)
- Mamba-2: 2,140 (architecture core)
- RetNet: 1,280 (architecture core)

---

## What changes in Stage 2

| Issue in Stage 1 | Stage 2 correction |
|---|---|
| Testing-level mismatch (complete PRAXIS vs Mamba/RetNet cores) | Track A: core vs core (matched core budgets). Track B: complete model vs complete model (matched total budgets). |
| Unmatched parameter budgets (3,056 / 2,140 / 1,280) | Parameter matching within 1% (3% max). Three tiers for Track A; matched tiers for Track B. |
| RetNet chunkwise not separated | Parallel, recurrent, and chunkwise reported separately with exact chunk sizes. |
| Mamba-2 no incremental-state API | Build and verify a faithful CPU incremental reference; no decoding claims without equivalence tests. |
| RetNet full decoder blocked (fairscale absent) | Attempt isolated venv install; if impossible, mark BLOCKED and use clearly labeled core wrapper (never presented as official decoder). |
| Single seed / smoke scale | At least 3 seeds for main comparisons where hardware permits. |

---

## Stage 1 limitations retained in all Stage 2 reports

1. Mamba-2 is a CPU mathematical reference (Triton/causal_conv1d absent).
2. RetNet full decoder blocked (fairscale absent).
3. RetNet chunkwise mode not numerically equivalent to parallel/recurrent at small chunk sizes (~7e-02 difference at chunk=4, seq=8).
4. Mamba-2 incremental-state API unsupported in Stage 1 (to be addressed in Stage 2 Phase 2).
5. RAM ~7.75 GB total (~1.87 GB available at audit time) → conservative sizes, sequential execution.

---

## Stage 2 directory (new work only)

`benchmarks/praxis_v2_vs_mamba2_retnet/stage2/`

- `stage2_protocol.md` — mandatory safeguards (this document's companion).
- `stage1_stage2_handoff.md` — this file.
- `common/` — shared interface, parameter counter, configs.
- `track_a/` — architecture-core competition.
- `track_b/` — complete language model competition.
- `reports/`, `manifests/`, `raw_results/logs/`, `correctness_tests/`.

Stage 1 directory `benchmarks/praxis_v2_vs_mamba2_retnet/` (without `stage2/`) remains intact.

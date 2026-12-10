# Stage 2 — Fair Architecture Competition (PRAXIS v2 vs Mamba-2 vs RetNet)

**Project:** MINK AI  
**Stage:** 2 — Fair Architecture Competition (Track A: architecture-core; Track B: complete language model)  
**Branch:** `stage2_fair_comparison` (created from Stage 1 baseline `architecture_network_files` @ `90a8e90`)  
**Date:** 2026-12-10  
**Environment:** Windows 11, Intel Core i7-10700 (8c/16t), 7.75 GB RAM, PyTorch 2.14.0+cpu (CPU forced)

**No winner declared. Results are mixed and task-dependent.**

## Contents

- `stage2_protocol.md` — mandatory safeguards (parameter matching, RetNet mode separation, Mamba-2 incremental-state gate)
- `stage1_stage2_handoff.md` — what carries forward from Stage 1 and what changes
- `reports/phase0_audit.md` — Phase 0 repository & environment audit
- `reports/stage2_final_report.md` — full final report (all sections A–K)
- `track_a/` — architecture-core competition
- `track_b/` — complete language model competition
- `common/` — shared interface, parameter counter, tokenizer, manifests
- `reports/`, `manifests/`, `raw_results/logs/` — reports, manifests, logs

## Key results (summary)

| Track | Parameter match (small tier) | Outcome |
|---|---|---|
| Track A (core) | PRAXIS 11,244 / Mamba-2 11,183 / RetNet 11,520 (max dev 1.81%, within 3%) | Mixed: Mamba-2 best at induction; RetNet best at long-range/selective/interference & fastest; PRAXIS marginal at modular arithmetic. No core winner. |
| Track B (complete LM) | PRAXIS 15,754 / Mamba-2 16,280 / RetNet 15,804 (max dev 2.09%, within 3%) | RetNet slight perplexity edge (24.07 vs 25.11/25.52) but all close & unconverged. Inconclusive. |

## Mandatory safeguards (implemented)

1. **Parameter matching:** actual instantiated parameters, tied weights counted once, only small tier within 3%; deviations reported honestly (medium borderline, large impossible for RetNet).
2. **RetNet modes:** parallel / recurrent / chunkwise reported separately; chunkwise shown not equivalent at small chunks.
3. **Mamba-2 incremental inference:** faithful CPU reference built and passed the equivalence gate (5/5, max err 4.17e-07) before any decoding claims.

## Honest limitations

- RetNet full decoder BLOCKED (fairseat absent) — RetNet uses an experimental core-wrapper LM, clearly labeled.
- Production MINK tokenizer (vocab 48,000) not trained — benchmark-only fallback byte tokenizer used, identical across contestants, clearly labeled.
- Only the small parameter tier matches within 3% for all three architectures.
- CPU only, tiny models, short training, synthetic data — indicative, not conclusive.

## Reproduction

```
cd D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2

# Parameter matching
python common\parameter_matching.py

# Track A training (example)
python track_a\train.py --architecture "PRAXIS v2" --tier small --seed 0 --steps 1000 --batch-size 4

# Track B dataset + training
python track_b\dataset_generation.py
python track_b\train.py --architecture "PRAXIS v2" --tier small --seed 0 --steps 600 --batch-size 8

# Track B inference
python track_b\inference.py
```

Results live under `track_a/raw_results/`, `track_b/raw_results/`, and `reports/`.

## Source integrity

Frozen PRAXIS v2 source and official Mamba-2 / TorchScale upstream sources were **never modified**. All SHA-256 hashes match the Stage 1 audit and were re-verified in Stage 2. All new code is confined to this `stage2/` directory.

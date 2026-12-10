# Stage 1 Summary — PASS / FAIL / BLOCKED Matrix

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet
**Stage:** 1 — Implementation Recovery and Correctness Validation
**Date:** 2026-12-10
**Environment:** Windows 11, Intel Core i7-10700 (8c/16t), 8 GB RAM,
Python 3.14.6, PyTorch 2.14.0+cpu (CPU forced).

**No winner declared. No performance ranking.**

---

## Overall result

| Metric | Count |
|---|---:|
| Total tests | 23 |
| PASS | 22 |
| FAIL | 0 |
| BLOCKED | 0 |
| UNSUPPORTED (honest) | 1 |

**Bottom line:** All executable tests pass. No failures. No blocked tests. One
honest UNSUPPORTED (Mamba-2 reference has no incremental-state API; not a bug).

---

## Per-architecture result matrix

| Architecture | Version | Testing level | Forward | Backward/Grads | Causality | Stability | State / Incremental | Equivalence | Status |
|---|---|---|---|---|---|---|---|---|---|
| **PRAXIS v2** | phase_ix (frozen) | complete model | PASS | PASS (66 grads, all finite) | PASS | PASS | PASS (continuation + reset) | PASS (chunk_kram vs sequential_kram) | **READY** |
| **Mamba-2** | CPU reference (mathematical port) | architecture core (mixer block) | PASS | PASS (8 grads, all finite) | PASS | PASS | UNSUPPORTED (no incremental API) | PASS (SSD parallel vs sequential) | **READY (core only)** |
| **RetNet** | TorchScale retention core (official) | architecture core (retention core) | PASS | PASS (5 grads, all finite) | PASS | PASS | PASS (recurrent state) | PASS (parallel==recurrent; chunkwise gap documented) | **READY (core only); full decoder BLOCKED** |

---

## Per-test detail

| Test | Architecture | Result | Measurement |
|---|---|---|---|
| praxis_basic_forward | PRAXIS v2 | PASS | shape (2,5,16), finite, loss finite, 3,056 params |
| praxis_backward | PRAXIS v2 | PASS | 66 grads, all finite, 0 missing, 0 zero, max|g|=0.70 |
| praxis_gradients_detail | PRAXIS v2 | PASS | grads present in all blocks |
| praxis_numerical_stability | PRAXIS v2 | PASS | 4 input cases, 0 NaN/Inf, worst|out|=3.77 |
| praxis_kram_equivalence | PRAXIS v2 | PASS | chunk_kram vs sequential_kram rel 2.77e-07 |
| praxis_state_continuation | PRAXIS v2 | PASS | split-with-state == single forward Δ=1.19e-07 |
| praxis_state_reset_reproducibility | PRAXIS v2 | PASS | fresh-state re-run identical Δ=0 |
| causality_praxis | PRAXIS v2 | PASS | future perturbation → earlier output unchanged Δ=0 |
| mamba2_basic_forward | Mamba-2 | PASS | shape (2,8,16), finite, 2,140 params |
| mamba2_backward | Mamba-2 | PASS | 8 grads, all finite, 0 missing, 0 zero |
| mamba2_numerical_stability | Mamba-2 | PASS | 5 input cases, 0 NaN/Inf |
| mamba2_ssd_equivalence | Mamba-2 | PASS | SSD parallel vs sequential worst rel 2.2e-07 |
| causality_mamba2 | Mamba-2 | PASS | earlier output unchanged under future perturbation Δ=0 |
| mamba2_incremental_state_unsupported | Mamba-2 | UNSUPPORTED | single-pass forward only; no incremental API |
| retnet_basic_forward_parallel | RetNet | PASS | shape (2,8,16), finite, 1,280 params |
| retnet_backward_parallel | RetNet | PASS | 5 grads, all finite, 0 missing, 0 zero |
| retnet_numerical_stability | RetNet | PASS | 5 input cases, 0 NaN/Inf |
| retnet_mode_equivalence | RetNet | PASS | parallel vs recurrent rel 2.1e-07 |
| retnet_modes | RetNet | PASS | par↔rec rel 3.3e-07; par↔chunk gap documented |
| retnet_recurrent_state | RetNet | PASS | recurrent == parallel rel 3.7e-07 |
| causality_retnet | RetNet | PASS | earlier output unchanged Δ=0 |
| batch_isolation | all three | PASS | unaffected example output Δ=0 (all three) |
| sequence_isolation_praxis | PRAXIS v2 | PASS | repeated identical request reproducible Δ=0 |

---

## Parameter accounting (inspected from parameter objects, not inferred)

| Architecture | Level | Total | Trainable | Non-trainable | Input embedding | Output head | Tied |
|---|---|---:|---:|---:|---:|---:|---:|
| PRAXIS v2 | complete model | 3,056 | 3,056 | 0 | 128 | 0 (tied) | 128 |
| Mamba-2 | architecture core | 2,140 | 2,140 | 0 | n/a (mixer block) | n/a | n/a |
| RetNet | architecture core | 1,280 | 1,280 | 0 | n/a (retention core) | n/a | n/a |

PRAXIS v2 input/output embedding tying **verified by inspecting parameter objects**
(`F.linear(hidden, embedding.weight)`; counted once to avoid double-counting).

---

## Honest limitations / blockers

1. **Mamba-2 official module unimportable** (Triton on Windows CPU). The
   executable result is a clearly-labeled **CPU mathematical reference**, never
   represented as optimized GPU Mamba-2 performance.
2. **RetNet full decoder BLOCKED** — `fairscale` not installed; only the
   official retention core is tested. No substitute decoder used.
3. **Testing-level mismatch:** PRAXIS v2 is a complete language model; Mamba-2
   and RetNet are architecture cores (no embedding / vocab head). Stage 2 must
   compare levels consistently (core↔core and model↔model separately) or add
   heads/embeddings to Mamba-2/RetNet.
4. **RetNet chunkwise mode** is an approximation: it equals parallel **exactly
   only when `chunk_size == sequence_length`**. Measured gap ~7e-02 relative at
   chunk=4. Reported, not assumed from docs.

---

## Stage 2 readiness

| Architecture | Ready? | Condition |
|---|---|---|
| PRAXIS v2 | YES | complete-model level |
| Mamba-2 | YES | architecture-core level only |
| RetNet | YES | architecture-core level only; full decoder blocked |

Proceed to Stage 2 only with the level mismatch acknowledged and the RetNet
full-decoder blocker documented. Do not declare a winner.

---

## Evidence location

- Full report: `stage1_implementation_report.md`
- Raw results: `raw_results/correctness/summary.json` + per-test JSONL
- Logs/runner: `raw_results/logs/run_all_tests.py`
- Parameter report: `raw_results/correctness/parameter_report.json`
- Manifests: `manifests/` (source hashes, dependency tree, environment)
- Preserved Stage 0 audit: `stage0_audit_record.md`

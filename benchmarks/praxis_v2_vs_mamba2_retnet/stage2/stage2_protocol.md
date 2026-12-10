# Stage 2 Protocol — Mandatory Safeguards

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet  
**Stage:** 2 — Fair Architecture Competition (Track A + Track B)  
**Date:** 2026-12-10  
**Branch:** `stage2_fair_comparison` (from Stage 1 baseline `architecture_network_files` @ `90a8e90`)

This document records the three mandatory corrections required before Stage 2 competition, per the Stage 2 master execution prompt. These safeguards are binding for all Stage 2 work.

---

## Requirement 1 — Parameter matching

### Stage 1 counts (unmatched)

| Architecture | Stage 1 count | Level tested |
|---|---:|---|
| PRAXIS v2 | 3,056 | Complete language model |
| Mamba-2 | 2,140 | Architecture core (mixer block) |
| RetNet | 1,280 | Architecture core (retention core) |

These counts do NOT represent matched parameter budgets. Stage 1 compared a complete PRAXIS language model against architecture cores. This is invalid for a fair competition and must be corrected.

### Binding rules

1. **Track A (architecture core):** Compare architecture cores using matched **core** parameter budgets. Exclude only the common external token embedding and vocabulary output interface.
2. **Track B (complete language model):** Compare complete language models using matched **total** parameter budgets (embeddings + decoder stack + final norm + output head).
3. Parameter matching must be based on **actual instantiated model parameters**, not theoretical estimates.
4. Distinguish and record: architecture-core trainable parameters, input embedding parameters, output head parameters, final normalization parameters, total trainable parameters, frozen parameters, tied parameters (counted once), non-trainable state buffers.
5. **Do not double-count tied parameters.**
6. Target parameter matching within **1%**; permit up to **3%** when structurally impossible. If no match within 3%, report the deviation — do not conceal or fabricate equality.
7. Establish **at least three usable parameter-budget tiers** for Track A (small / medium / large), subject to local memory constraints. Track B: as many matched total-model tiers as resources permit.
8. **Do not** increase a parameter count using meaningless unused parameters. **Do not** remove functional components just to force equality. The original architecture must remain intact.
9. For every configuration, record: exact parameter count, hidden dimension, number of blocks/layers, architecture-specific config, vocabulary size (where applicable), tying status, total and component-level counts.

### Implementation

- `stage2/common/` contains the shared parameter counter and configuration generator.
- `stage2/track_a/configurations.json` and `stage2/track_a/parameter_report.json`.
- `stage2/track_b/configurations.json` and `stage2/track_b/parameter_report.json`.

---

## Requirement 2 — RetNet chunkwise mode reported separately

### Binding rules

1. Benchmark **parallel mode** separately.
2. Benchmark **recurrent mode** separately.
3. Benchmark **chunkwise mode** separately.
4. Record the **exact chunk size** for every chunkwise experiment.
5. Reproduce the Stage 1 observation where practical (chunkwise ≠ parallel at small chunk sizes; equal at chunk size == sequence length).
6. Measure numerical differences against parallel and recurrent references.
7. Test chunk sizes systematically: 1, 4, 8, 16, and chunk size == sequence length (where supported). Report unsupported combinations honestly.
8. **Do not pool** different RetNet execution modes into one number.
9. **Do not call** chunkwise mode equivalent to other modes unless measured results establish equivalence for the tested configuration.

### Implementation

- `stage2/common/adapters/retnet_adapter.py` exposes `forward_parallel`, `forward_recurrent`, `forward_chunkwise(chunk_size=...)`.
- All RetNet results record mode + chunk size.
- `stage2/track_a/reports/track_a_report.md` and `stage2/track_b/reports/track_b_report.md` report each mode separately.

### Stage 1 observation to reproduce

At `embed_dim=16, value_dim=16, num_heads=4, chunk_size=4, seq_len=8`:
- parallel vs recurrent: relative difference ~2e-07 (equivalent)
- parallel vs chunkwise: relative difference ~7e-02 (NOT equivalent at small chunk)
- parallel vs chunkwise at chunk_size == seq_len: exact equality (relative difference 0)

---

## Requirement 3 — Mamba-2 incremental inference must be implemented and verified

### Binding rules

1. Stage 1's Mamba-2 CPU reference only exposed single-pass `forward()`. No verified incremental-state inference API.
2. Do **not** invent a workaround or claim autoregressive decoding performance from an unsupported implementation.
3. Build a faithful incremental-state CPU reference based on the official Mamba-2 implementation (`mamba2_simple.py`, `ssd_minimal.py`). Trace every state update to official source.
4. Required state components (as applicable): causal convolution cache, selective state-space recurrence, SSM state, time-step transformation, input-dependent parameters, discretization/recurrence, gating, output projection, state init/reset.
5. New API in a separate Stage 2 module. **Never edit the Stage 1 reference or official upstream files.**
6. API must support: initialize state, reset state, process complete sequence, process one token, process multi-token continuation, return updated state, support batches.

### Mandatory equivalence tests

Compare:
1. One complete forward pass over a sequence.
2. Sequential single-token processing over the same sequence.
3. Multi-token chunked continuation.
4. Different batch sizes.
5. Different sequence lengths.
6. State reset behavior.
7. Independent sequences with independent states.
8. Multiple randomized inputs and parameter seeds.

The final concatenated incremental outputs must match full-sequence outputs within a justified numerical tolerance (FP32). Record max absolute error, relative error, tolerance.

**Gate:** No incremental decoding claims without passing equivalence tests. If exact equivalence cannot be established, Mamba-2 incremental remains UNSUPPORTED and no decoding speed is published.

### Implementation

- `stage2/track_a/incremental_inference/mamba2_incremental.py` (separate module).
- `stage2/track_a/incremental_inference/test_equivalence.py`.
- Results in `stage2/track_a/incremental_inference/raw_results/`.

---

## Stage 2 execution rules (carried from Stage 1, binding)

- Local CPU only. No cloud, no GPU, no distributed compute.
- 8 GB RAM. Run sequentially. Small conservative sizes. Monitor memory. Stop cleanly if dangerous.
- Preserve all Stage 1 evidence. Never modify frozen PRAXIS source or official upstream source.
- Do not declare a winner in advance. Do not fabricate results. Report unfavorable results honestly.
- Every result must have an underlying raw result/log.
- CPU thread counts tested: 1, 2, 4, 8 (16 optional).

---

## Source integrity

- Frozen PRAXIS v2: `D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py` (hash `F2F88BDE…`) — NEVER modified.
- Official Mamba-2 upstream: commit `e9594ce…` — NEVER modified.
- Official TorchScale upstream: commit `4d1e0e8…` — NEVER modified.
- All new code lives under `benchmarks/praxis_v2_vs_mamba2_retnet/stage2/`.

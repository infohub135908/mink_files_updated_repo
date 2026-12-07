# Phase X Failure Taxonomy (`phase_x/research/failure_taxonomy.md`)

**Evidence Base:** [`baseline_reproduction.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_x/experiments/results/baseline_reproduction.csv), [`diag_distractor_and_gate.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_x/experiments/results/diag_distractor_and_gate.csv), [`diag_multihop_rootcause.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_x/experiments/results/diag_multihop_rootcause.csv)

---

## 1. Taxonomy of Empirical & Architectural Failures

### Class I — Residual Amplification & High-Distractor Variance (`ISSUE-01`)
- **Symptom:** Frozen `PRAXIS-V2` achieves `1.0` on `distractor_20/32`, but shows erratic convergence/stability on `distractor_64` (`0.9375, 1.0, 1.0` at `37.7K` in Phase X reproduction; `1.0 / 0.0625` at `38.1K` in Phase IX).
- **Telemetry (`diag_distractor_and_gate.csv`):**
  - During the diffuse pre-convergence regime (`step 300–700`), `blk0_delta_ratio` surges (`2.59 -> 3.97 -> 7.15`, up to `14.00` in Phase IX failure), while `blk0_target_attn` hovers at `0.0003–0.0630` before snapping to `0.992–0.996` (or `blk1_target_attn` snapping to `0.976` if `blk0` recovers).
  - Unconstrained `Anchor_0` residual projections + `SwiGLU` allow step-1..700 entropy diffusion (`attn_entropy 1.67–2.22`) to inflate residual norms without damping.

### Class II — Long-Distance Collapse & Blind Gating + `o_norm` Noise Inflation (`ISSUE-02`, `ISSUE-08`)
- **Symptom:** At `dist=128` (`batch=8, 900 steps`), BOTH gated (`0.0312, 0.0312, 0.0391`) and ungated (`0.0234, 0.1250, 0.0312`) frozen `PRAXIS-V2` fail!
- **Dual Mechanism Revealed by Telemetry (`diag_distractor_and_gate.csv`):**
  1. **`o_norm` Inflation When Un-gated:** Removing `out_gate` (`v2_long_assoc128_ungated` seed 0) drove `blk2_delta_ratio` to **`8.5179`** and `blk3_out_rms` to **`11.2346`**, because `RMSNorm(dh)` stretches near-zero unmatched KRAM reads up to norm `sqrt(dh)`!
  2. **Pre-Memory Gate Blindness + Diffuse `Anchor_0` Lock-On:** Meanwhile `out_gate(u)` (in `v2_long_assoc128_gated`) depends only on pre-memory `u` (`blk2_gate_q = 0.60–0.73`), failing to suppress noise cleanly without choking long-range gradients on `long_assoc_64` (`0.0903` Phase IX), AND at `dist=128` (`seq_len=147`), **`Anchor_0` attention never sharpens within `900` steps (`blk0_target_attn = 0.0068–0.1148`)** while KRAM's fast uniform decay (`alpha_0 = 0.8808 -> 0.88^128 = 1e-7`) carries zero signal past ~40 tokens.

### Class III — V2 Short-Context LM Regression vs V1 (`ISSUE-03`)
- **Symptom:** Verified `+0.0654` nats (`400` st: `2.9118` vs `2.8464`) to `+0.1084` nats (`500` st: `2.9088` vs `2.8004`) lag relative to `PRAXIS-V1`, while still beating `GQA` (`3.3911` / `3.4833`).
- **Root Cause:** V2 damped initial KRAM gain to `0.125×` (`res_scale=0.25 × sigmoid(0)=0.5`), reduced `write.bias` from `0.5` (`V1`) to `0.0`, replaced energy-preserving readout with `o_norm`, and shifted `KRAM` behind `Anchor`.

### Class IV — Cold Multi-Hop Compositional Saddle (`ISSUE-04`, `ISSUE-09`)
- **Symptom:** Every 4-layer control (`GQA`, `V1`, `V2`) stays stuck at exact `1/chains` in-context chance (`28.1%–34.0%` on `two_hop`; `45.0%–49.7%` on `three_hop`).
- **Diagnostic (`diag_multihop_rootcause.csv`):**
  1. Under `edge_parity=0` train / `edge_parity=1` eval, `v2_4L_aux_hop1` (`A-S-K-K`) scored `0.026 / 0.000` on `hop1_probe_acc`, whereas removing `SharedKV` (`v2_4L_all_anchor_aux_hop1`) raised `hop1_probe_acc` to **`0.156 / 0.276`** — showing `SharedKV` limits layer-1 key expressivity, **AND** even with `all_anchor` or `GQA 4L`, sparse cold random init suffers from **bilinear `QK` saddle trapping & shortcut overfitting** (`edge_parity` memorization).

### Class V — Systems, Streaming & Generator Defects (`ISSUE-05`, `ISSUE-06`, `ISSUE-07`, `ISSUE-10`)
- **`ISSUE-05` (`CRITICAL`):** `PRAXISState.v_anchor0` carryover crashes on `L >= 8` (`41M/313M`) unequal chunks (`RuntimeError` shape `8 vs 4`) and leaks stale values on equal chunks.
- **`ISSUE-07` (`HIGH`):** Frozen `V2` ignores `backend="flash_attn"` and `"sdpa"`, executing quadratic eager attention and lacking `next_token_loss_chunked`.
- **`ISSUE-06` (`HIGH`):** Un-fused KRAM chunk loop + buffer re-allocations cost `1.92×` short-`T` CPU slowdown vs `GQA`, and `V=48K` logits cost `389.5 ms` at `d=128, T=1024`.
- **`ISSUE-10` (`HIGH`):** Phase VIII/IX `unique_associative` uses inert non-record filler (`no competing decoy pairs`), non-independent `distractors + query_distance`, `gen_conditional` permits `vals_a == vals_b`, and `gen_temporal_override` fixes target index at `keys[0]`.

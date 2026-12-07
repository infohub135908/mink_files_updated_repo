# Phase IX Failure Log & Root-Cause Resolutions

All failures encountered during Phase IX experimentation, testing, and debugging are logged verbatim here without deletion, alongside root causes, resolutions, and verification status.

---

## Failure #1 — Inherited Phase VIII Weakness on `distractor_heavy` (`5.21%`)
- **Symptom:** On `unique_associative(records=6, distractors=20, query_distance=20, seq_len=61)`, Phase VIII `PRAXIS` scored `0.0521` (3-seed mean) vs `0.0330` for `GQA`.
- **Diagnosis (`task-298`, `phase9a_distractor_diagnosis.csv`):**
  1. Extending training from 700 to 2,100 steps did NOT recover Phase VIII `PRAXIS` (`acc_700=0.0208 -> acc_2100=0.0208/0.0260`).
  2. Representation diagnostics showed 100% separation by `kram0_delta_ratio` (`||x_after_kram0 - x_0|| / ||x_0||`): whenever `kram0_delta_ratio <= 1.05`, `PRAXIS` scored `0.9688–1.0000`; whenever `kram0_delta_ratio >= 3.88` (observed `10.64–32.34` on `distractor_heavy`), `PRAXIS` collapsed to `0.0052–0.0469`, `key_abs_cos_sim` rose up to `0.8344`, and `Anchor_1` target attention collapsed to `0.035–0.195`.
  3. Compounding factor: Phase VIII `KRAM.decay.bias = 2.0` (`alpha ≈ 0.881`) decays signals over `d=40` filler tokens by `0.881^40 ≈ 0.0062`, while unbounded `KRAM_0` + `FFN_0` residuals overwhelm `x_0` (`||x_0|| ≈ 1.0`) before `Anchor_1(KV)` reads it.

---

## Failure #2 — `task-331` Crash in `phase9a_test_fixes.py` (`ValueError: too many values to unpack`)
- **Symptom:** While running `phase_ix/scripts/phase9a_test_fixes.py` (`distractor_heavy_20_20`), variants `gqa`, `praxis_v1`, `v2_onorm_only`, and `v2_onorm_gate` completed (8 rows), and the run crashed at `v2_onorm_gate_anchor0` with:
  ```text
  File "phase_ix/scripts/phase9a_test_fixes.py", line 62, in measure_v2_diag
      x1, st0 = model.blocks[0](x)
  ValueError: too many values to unpack (expected 2, got 4)
  ```
- **Partial Observed Numbers Before Crash (preserved verbatim from `task-331`):**
  - `gqa` (`distractor_heavy_20_20`): `seed=0 -> 0.0781`, `seed=1 -> 0.0417`
  - `praxis_v1` (`distractor_heavy_20_20`): `seed=0 -> 0.0260`, `seed=1 -> 0.0260`
  - `v2_onorm_only` (`distractor_heavy_20_20`): `seed=0 -> 0.0156 (kram0_delta_ratio=9.12)`, `seed=1 -> 0.0104 (kram0_delta_ratio=5.63)`
  - `v2_onorm_gate` (`distractor_heavy_20_20`): `seed=0 -> 0.0312 (kram0_delta_ratio=6.42)`, `seed=1 -> 0.0260 (kram0_delta_ratio=7.07)`
- **Important Empirical Lesson from Failure #2:** Adding per-head `o_norm` (`RMSNorm(dh)`) and `out_gate` inside `KRAMBlockV2` with `res_scale=0.5` was **insufficient**: `kram0_delta_ratio` still grew to `5.63–9.12` (because `RMSNorm(dh)` outputs norm `sqrt(d) = 5.66` vs `||x_0|| = 1.0`, and `FFN_0` / `res_scale` remain unconstrained), and `v2_onorm_only`/`v2_onorm_gate` stayed at chance (`1.0%–3.1%`).
- **Code Bug Root Cause:** `measure_v2_diag` assumed `model.blocks[0]` was always a `KRAMBlockV2` (2-tuple return), whereas `v2_onorm_gate_anchor0` places `AnchorGQABlockV2` at index 0 (4-tuple return).
- **Resolution:** Update `measure_v2_diag` to dispatch cleanly on `isinstance(blk, KRAMBlockV2)` vs `AnchorGQABlockV2`, and test stronger architectural hypotheses (`Anchor` before `KRAM`, bounded/zero-init `KRAM` residuals, longer-horizon decay initialization, and selective write/surprise gating).

---

## Failure #3 — `audit_module_bottlenecks` Attribute & Schedule Mismatch
- **Symptom:** Running `phase9f_deep_audits.py --only-bottlenecks` raised `AttributeError: 'KRAMBlockV2' object has no attribute 'key_ctx'` after the default `PRAXISV2Config.schedule` moved `Anchor` to block 0 and `KRAM` to blocks 2–3.
- **Resolution:** Refactored `audit_module_bottlenecks()` to inspect `c.schedule` dynamically with `isinstance(b, KRAMBlockV2)`, reference `kram_blk.ctx` / `kram_blk.n1`, and profile `V=512` + `V=48,000` LM heads and `GQATransformerBlock` cleanly (`24` rows recorded in `phase9j_module_bottlenecks.csv`).

---

## Failure #4 — Architectural Capability Ceilings Discovered in Phase IX
1. **`distractor_64` High-Interference Instability (Seed 1):** While `PRAXIS-V2` solved `distractor_heavy_20_20` (`1.0000` across 3 seeds) and `distractor_32` (`1.0000` across 2 seeds), at `64` distractors (`lr=3e-3, d=32`), seed 0 reached `1.0000` while seed 1 collapsed to `0.0625` (`blk0_delta_ratio=13.9975`). High initial learning rates without warmup still permit occasional `Anchor_0+FFN_0` blowup under extreme filler ratios.
2. **Sparse-Supervision Long-Distance Associative Ceiling (`long_assoc`):** Beyond `dist >= 64` at `batch=6..8, 900 steps`, all models (`GQA`, `PRAXIS-V1`, `PRAXIS-V2`) stalled near random chance (`0.02–0.07`). Removing KRAM's learned output gate (`no_kram_out_gate` in Phase IX-I) resolved `long_assoc_64` to **`1.0000 / 1.0000`** (`praxis_v2_complete = 1.0 / 0.0903`), exposing a genuine gradient-gating vs dense-LM (`2.9395` vs `3.0216`) tradeoff.
3. **4-Layer Cold Multi-Hop Composition (`IX-C`):** On `two_hop` (`35.1%`) and `three_hop` (`51.9%`), 4-layer tiny models across all architectures (`GQA`, `V1`, `V2`) plateaued near random chance under 1-token terminal cross-entropy without intermediate chain-of-thought supervision.
4. **OOD Length Extrapolation Variance (`IX-M`):** Training only up to `dist=8` and evaluating at `dist=32` yielded `0.9740` on seed 1 but `0.4687` on seed 0 (`mean 0.7214`, vs `GQA 0.0443`).

---

## Failure #5 — Hardware Boundary Check (`AMD MI300X / >40M Training`)
- **Symptom:** `praxis_amd_smoke_test.py --variant praxis_v2` exited non-zero (`EXIT=1`) with `RuntimeError: BLOCKED: requires a real AMD ROCm/HIP device...`.
- **Disposition:** Fail-closed guard works as designed. `41M` and `313M` training remain analytical/meta-verified until MI300X GPU access is provisioned.

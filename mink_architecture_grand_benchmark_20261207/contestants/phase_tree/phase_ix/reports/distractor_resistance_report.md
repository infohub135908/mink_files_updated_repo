# Phase IX-A: Distractor Resistance & Root-Cause Diagnosis Report

**Data Sources:**
- Root-cause & difficulty ladder (42 runs): `phase_ix/experiments/results/phase9a_distractor_diagnosis.csv`
- Controlled fix comparison (57 runs): `phase_ix/experiments/results/phase9a_fix_comparison.csv`
- Probe runs & partial early failure log: `phase_ix/audits/failure_log.md` (`task-331`, `task-366`)

---

## 1. Exact Reproduction & Failure Diagnosis (`phase9a_distractor_diagnosis.csv`)

1. **Long-Horizon Schedule Check (`records=6, distractors=20, distance=20`, `seq_len=61`, 2,100 steps):**
   - Extending training 3× beyond Phase VIII (`700 -> 2,100` steps) did **not** fix Phase VIII `PRAXIS-V1`: `eval_acc` stayed at `0.0260` (seed 0) and `0.0469` (seed 1) (`acc_700=0.0208 -> acc_2100=0.0208/0.0260`). `GQA` climbed slowly to `0.1042` / `0.0521` (`acc_2100 = 0.1302 / 0.0990`).
2. **Controlled Difficulty Ladders (`steps=1,000`, `PRAXIS-V1` vs `GQA`):**
   - **Distractor ladder (`records=4, distance=8`, `distractors = 0, 4, 8, 16, 20, 32, 64`):**
     - `PRAXIS-V1` scored `0.9740–1.0000` across `distractors = 0..20` (`GQA: 0.0938–0.1927`), hit a sharp phase transition at `distractors=32` (seed 1 `0.9688` vs seed 0 `0.0260`), and collapsed on both seeds at `distractors=64` (`0.0052`, `0.0156`).
   - **Record-count ladder (`distractors=16, distance=8`, `records = 1, 2, 4, 6, 8`):**
     - `PRAXIS-V1` scored `1.0000` for `records = 1, 2, 4`, then collapsed at `records=6` (`0.0104`, `GQA: 0.0365`) and `records=8` (`0.0365`, `GQA: 0.0313`).
3. **Smoking-Gun Representation Correlation (All 42 Diagnostic Runs):**
   - Whenever `kram0_delta_ratio` (`||KRAM_0(x_0) - x_0|| / ||x_0||`) stayed **`<= 1.05`**, `PRAXIS-V1` solved retrieval at **`0.9688–1.0000`**, `Anchor_1` target attention reached **`0.8236–0.9979`** (max-head mass, except 16-distractor seed 1 `0.0961` solved in Anchor_2), and stored key `|cos_sim|` stayed `0.359–0.571`.
   - Whenever `kram0_delta_ratio` blew up to **`3.886–32.339`** (`records >= 6`, `distractors=32` seed 0 `7.54`, `distractors=64` `5.13–8.59`, `distractor_heavy_20_20` `10.64–32.34`), `PRAXIS-V1` collapsed to **`0.0052–0.0469`**, stored key `|cos_sim|` collapsed toward **`0.821–0.834`**, and `Anchor_1` target attention flattened to **`0.035–0.195`**.

---

## 2. Mechanistic Cause & Why Naive Normalization Was Insufficient

1. **Dual Failure Mechanism in Phase VIII `[KRAM -> Anchor-KV -> Anchor-SharedKV -> KRAM]`:**
   - **Horizon decay:** With default `KRAM.decay.bias = 2.0` (`alpha ≈ 0.881`), `40` distractor/distance tokens attenuate early record states by `0.881^40 ≈ 0.0062`.
   - **Early optimization gradient instability:** During early steps on heavy-distractor sequences (`1` supervised answer token per `61–95` tokens), `Anchor_1` softmax attention has tiny initial signal (`~1/60`). Noisy gradients pass back through `KRAM_0 + FFN_0`, blowing up `KRAM_0`'s output delta (`4×–32×` `||x_0||`) and smearing `x_0` **before** `Anchor_1` ever sees uncorrupted embeddings + `LowRankKeyContext(u_{t-1})`.
2. **Disproving Naive Hypotheses (`task-331`, `task-366`, `phase9a_fix_comparison.csv`):**
   - Adding per-head `o_norm` (`RMSNorm(dh)`) + `out_gate` + smaller `res_scale=0.25..0.5` while **keeping `KRAM` at Layer 0** (`v2_kram0_onorm_gate`) **still collapsed on 2/3 seeds** on `distractor_heavy_20_20` (`0.0521, 0.0260, 0.8490`, mean **`0.3090`**) and **both seeds** on `distractor_64` (`0.0417, 0.0469`, mean **`0.0443`**).
   - Even initializing `KRAM_0` `out_proj std=0.002`, `write.bias=-1.0`, `decay.bias=3.5` (`task-366` `kram0_small_init`) still blew up (`blk0_delta=8.624`, `acc=0.0313`).
   - Only freezing `KRAM_0` for 300 warmup steps (`kram0_warmup_freeze300 -> acc=1.0000, blk0_delta=0.877`) or **architecturally moving `Anchor(KV)` ahead of `KRAM`** prevented `Anchor(KV)` representation smearing without training-schedule hacks.

---

## 3. Controlled Architecture Fix Comparison (`phase9a_fix_comparison.csv`)

`v2_anchor0` uses macro-block **`[Anchor(KV) -> Anchor(SharedKV) -> KRAM -> KRAM]`** (`38,096` tiny params vs `37,152` `gqa`, `37,752` `praxis_v1`) with KRAM per-head `o_norm`, sigmoid `out_gate`, and `res_scale_init = 0.25`.

| Task | `GQA` Mean (Seeds) | `PRAXIS-V1` Mean (Seeds) | `v2_kram0_onorm_gate` Mean | **`v2_anchor0` (`A_kv,A_sh,K,K`)** | `v2_anchor0_interleaved` (`A_kv,K,A_sh,K`) |
|---|---:|---:|---:|---:|---:|
| **`distractor_heavy_20_20`** (`3` seeds) | `0.0764` (`0.0781,0.0625,0.0885`) | `0.3455` (`0.0260,0.0104,1.0`) | `0.3090` (`0.0521,0.0260,0.8490`) | **`1.0000`** (`1.0, 1.0, 1.0`) | **`1.0000`** (`1.0, 1.0, 1.0`) |
| **`distractor_32`** (`2` seeds) | `0.1302` (`0.1250,0.1354`) | `0.2396` (`0.4635,0.0156`) | — | **`1.0000`** (`1.0, 1.0`) | **`1.0000`** (`1.0, 1.0`) |
| **`distractor_64`** (`2` seeds) | `0.0912` (`0.1302,0.0521`) | `0.5209` (`0.0417,1.0`) | `0.0443` (`0.0417,0.0469`) | **`0.5313`** (`1.0, 0.0625`) | `0.5026` (`0.0260,0.9792`) |
| **`assoc_base`** (`2` seeds, 700 steps) | `0.0886` (`0.0781,0.0990`) | `0.5287` (`1.0,0.0573`) | — | **`1.0000`** (`1.0, 1.0`) | `0.7604` (`1.0, 0.5208`) |
| **`collision_base`** (`2` seeds, 700 steps) | `0.3568` (`0.3333,0.3802`) | **`1.0000`** (`1.0,1.0`) | — | **`1.0000`** (`1.0, 1.0`) | **`1.0000`** (`1.0, 1.0`) |
| **`mink_tech_lm`** (val_loss ↓, `d=64`) | `3.3678` (`3.4021,3.3335`) | **`2.8752`** (`2.9110,2.8394`) | — | **`2.9179`** (`2.9294,2.9063`) | `2.9233` (`2.9266,2.9199`) |

---

## 4. Honest Remaining Boundaries

1. **`distractor_heavy_20_20` & `distractor_32` SOLVED (`1.0000`):** `v2_anchor0` completely eliminates the `Phase VIII` `distractor_heavy` failure (`5.21% -> 100.00%` across 3 seeds, while also hitting `100.0%` on `distractor_32`, `assoc_base`, and `collision_base`, and staying within `+0.04` nats of `V1` and `-0.45` nats ahead of `GQA` on 300-step MINK LM).
2. **`v2_anchor0` vs `v2_anchor0_interleaved`:** Paired `Anchor-KV -> Anchor-SharedKV` ahead of `KRAM -> KRAM` beat interleaving `Anchor` and `KRAM` (`assoc_base`: `1.0000` vs `0.7604`; `mink_tech_lm`: `2.9179` vs `2.9233`).
3. **Unresolved Boundary at `distractor_64` (`T=87`–`95` tiny `d=32`, constant `lr=3e-3`):** On `distractor_64`, `v2_anchor0` achieved `1.0000` on seed 0 (`blk0_delta_ratio = 3.63`) but failed on seed 1 (`0.0625`, `blk0_delta_ratio = 14.00`), showing that even `Anchor_0 + FFN_0` can suffer optimization blowup at `64` distractors without warmup or larger width (`d >= 64`). Multi-macro-block scaling & LM behavior of `v2_anchor0` are tested next in Phase IX-D/E/I.

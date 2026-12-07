# Prior Art, Architectural Lineage & Novelty Review (`Phase X-N`)

This review rigorously maps MINK-PRAXIS mechanisms and Phase X candidate improvements to published literature so every design choice is explicitly classified as **Original**, **Adapted**, or **Directly Based on Prior Work** without inflated novelty claims.

---

## 1. Literature Analysis & Relevance to MINK-PRAXIS

### 1.1 Gated Delta Networks (`arXiv:2412.06464`)
- **Mathematical Motivation:** Combines Mamba2-style scalar forgetting $\alpha_t \in (0,1)$ with DeltaNet's Householder/delta error update $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$, computed cleanly via chunkwise WY representation (`I + A_n` unitriangular solves).
- **Mapping to PRAXIS:** Existing `chunk_kram` and `sequential_kram` (`src/operations/kram_ops.py`) are **Directly Adapted from Gated DeltaNet's WY chunkwise formulation**, specialized with unit-normalized keys $\hat{k}_t$, `LowRankKeyContext` 1-step key/query conditioning, and hybrid pairing with exact softmax `Anchor-GQA` + `Anchor-SharedKV`.

### 1.2 Kimi Linear (`arXiv:2510.26692`)
- **Mathematical Motivation:** Hybridizes linear recurrent attention layers (Kimi Delta Attention, KDA) interleaved periodically (`3:1` or macro-block) with full softmax MLA/GQA attention layers, noting pure linear RNNs struggle with arbitrary-distance exact recall.
- **Mapping to PRAXIS:** Validates MINK-PRAXIS's core hybrid thesis (`KRAM` + exact `Anchor-GQA`), while PRAXIS adds **cross-layer KV sharing (`Anchor-SharedKV`)** (`4×` KV cache compression at `313M`) and **cross-layer Anchor value residuals**.

### 1.3 Gated DeltaNet-2 (`arXiv:2605.22791` — Referenced via Prompt)
- **Architectural Concept:** Addresses interference and erasure coupling in DeltaNet by **decoupling erasure/forgetting strength from new-value commitment/write control** (and conditioning update dynamics cleanly across conflict/overwrite boundaries) rather than tying both to a single $\beta_t$.
- **Conflict/Compatibility Audit with PRAXIS:** Directly compatible with `chunk_kram`! Wait: check the WY algebraic identity if erasure strength $\beta^{\text{erase}}_t$ differs from write strength $\beta^{\text{write}}_t$:
  $$S_t = \alpha_t \big(I - \beta^{\text{erase}}_t \hat{k}_t \hat{k}_t^\top\big) S_{t-1} + \beta^{\text{write}}_t \hat{k}_t v_t^\top$$
  Verify the exact algebra before coding! Notice:
  $$S_t = \alpha_t S_{t-1} + \hat{k}_t \Big(\beta^{\text{write}}_t v_t - \beta^{\text{erase}}_t (\alpha_t S_{t-1})^\top \hat{k}_t\Big)^\top$$
  LOOK AT HOW CLEAN THAT IS!! If we factor $\tilde{v}^{\text{target}}_t = \frac{\beta^{\text{write}}_t}{\beta^{\text{erase}}_t} v_t$ — OR better yet, solve WY directly with $A_n = ((\beta^{\text{erase}}_n \hat{K}_n)\hat{K}_n^\top) \odot D^{\text{strict}}_n$, $W_n = L_n^{-1}(\beta^{\text{erase}}_n e^{g_n}\hat{K}_n)$, and $U_n = L_n^{-1}(\beta^{\text{write}}_n V_n)$!!
  Check $t=0$ in chunk (`S_0` initial state, $\alpha_0, g_0=\log\alpha_0$):
  $e_0 = \beta^{\text{write}}_0 v_0 - \beta^{\text{erase}}_0 \alpha_0 S_0^\top \hat{k}_0 = (U_0 - W_0 S_0)_0$ when $U_0 = \beta^{\text{write}}_0 V_0$ and $W_0 = \beta^{\text{erase}}_0 \alpha_0 \hat{k}_0$!
  For $t=1$: $\tilde{v}_1 = \beta^{\text{write}}_1 v_1 - \beta^{\text{erase}}_1 \big(\alpha_1 \alpha_0 S_0 + \alpha_1 \hat{k}_0 \tilde{v}_0^\top\big)^\top \hat{k}_1 = \beta^{\text{write}}_1 v_1 - (\beta^{\text{erase}}_1 e^{g_1}) \hat{k}_1^\top S_0 - (\beta^{\text{erase}}_1 \alpha_1 \hat{k}_1^\top \hat{k}_0)\tilde{v}_0$!
  Rearranging: $\tilde{v}_1 + A_{1,0}\tilde{v}_0 = \beta^{\text{write}}_1 v_1 - (L W)_1 S_0$!! **IT IS AN EXACT WY UNITRIANGULAR SOLVE WITH ZERO EXTRA FLOPs!** We can test both forward & gradient parity against sequential recurrence directly!

### 1.4 Integral DeltaNet (`arXiv:2611.32063` — Referenced via Prompt)
- **Architectural Concept:** Augments fast decaying memory with a slower integrated / multi-timescale memory state (slow trace accumulating or smoothing transitions over long contexts) to bridge the fast-forgetting gap (`alpha^64 -> 0`) without blowing up state rank.
- **Compatibility Audit with PRAXIS:** Compatible with KRAM if parameterized within the same head dimension (e.g., splitting heads into fast-decay heads + slow/integrated heads via head-specific decay bias initialization `linspace`, or an explicit slow low-overhead state). Multi-timescale head biases add **zero extra parameters** and **zero extra FLOPs** (`Alibi/decay-spectrum` vs second matrix state, which doubles matrix state!). We should test BOTH head-spectrum multi-timescale decay (`0` FLOPs) AND explicit fast+slow two-state KRAM independently!

### 1.5 Linear Attention Architectures & Cross-Layer Routing (`arXiv:2607.07953` — Referenced via Prompt)
- **Architectural Concept:** Examines expressivity limits of hybrid linear/softmax blocks when cross-layer information cannot route iteratively or refine queries cleanly across stages (`1-hop` vs `2-hop/3-hop` composition).
- **Mapping to PRAXIS:** Directly diagnoses **two exact PRAXIS bottlenecks**: (1) `Anchor-SharedKV` only reads static Layer-0 keys/values, and (2) single-pass 4-layer stacks lack intermediate query/state refinement for cold multi-hop composition (`Phase X-E`).

### 1.6 Titans (`NeurIPS 2025` — Test-Time Memorization)
- **Architectural Concept:** Surprise-driven test-time memory updates (writing strongly when gradient/prediction error is large, gated momentum/forgetting).
- **Mapping to PRAXIS:** KRAM already has implicit surprise magnitude $\|v_t - (\alpha_t S_{t-1})^\top \hat{k}_t\|$ inside its delta residual, **but ignores it at read time (`o_norm` erases read magnitude completely!)** and ties erase/write via $\beta_t$. Using retrieval energy / match confidence instead of blind pre-memory `out_gate(u)` avoids the `out_gate -> 0` failure on `long_assoc_64` while keeping noise suppressed in LM (`ISSUE-02`).

---

## 2. Classification Matrix of Candidate Phase X Contributions

| Mechanism | Lineage Classification | Exact Problem Targeted |
|---|---|---|
| `chunk_kram` WY core | **Directly Based on Gated DeltaNet (adapted with unit-key & FP32 solves)** | Linear-time chunkwise parallel training |
| `Decoupled Erase/Write KRAM` | **Adapted from Gated DeltaNet-2** (exact generalized $U/W$ WY solve) | `ISSUE-08`: simultaneous erase/write over-coupling |
| `Multi-Timescale / Slow-Fast Head Decay Spectrum` | **Adapted from Integral DeltaNet / multi-scale RNNs** | `ISSUE-08` & `Phase X-D`: $>64$-token retention |
| `Anchor_0` Residual Normalization / Stabilized `Anchor-GQA` | **Original diagnosis & fix for Phase IX `blk0_delta_ratio=14.0`** | `ISSUE-01`: `distractor_64..128` blowup |
| `Retrieval-Energy Preserving KRAM Output Scaling` (`no o_norm` or energy-modulated gate) | **Original root-cause fix inside PRAXIS** | `ISSUE-02` & `ISSUE-03`: fixes both `long_assoc >= 64` AND `+0.11..0.14` V2 LM lag! |
| `2-Tap / Causal Conv LowRankKeyContext` | **Original extension of PRAXIS `KeyCtx`** | `ISSUE-09`: `conditional` & local syntax modeling |
| `Cross-Layer Query Refinement / Iterative Hop Routing` | **Adapted from Cross-Layer Routing / Loop-Refinement insights** | `ISSUE-04`: cold `2-hop` and `3-hop` reasoning |
| `Per-Chunk v_anchor0 Refresh + SDPA/Vectorized chunk_kram` | **Original systems bug fix & optimization** | `ISSUE-05`, `ISSUE-06`, `ISSUE-07`: `L>=8` streaming + CPU/GPU efficiency |

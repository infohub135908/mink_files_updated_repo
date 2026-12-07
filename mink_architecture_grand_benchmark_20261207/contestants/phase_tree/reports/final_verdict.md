# Final Verdict — MINK AI Total Architecture Redesign

## Verdict Category: **4. READY FOR GPU SMOKE TEST**

*(Per Section 19 rubric: CPU validation is sufficiently complete to justify real MI300X hardware smoke testing and a controlled 41M GPU pilot. Awarding Level 5 `READY FOR CONTROLLED TRAINING PILOT` is withheld because MI300X hardware smoke tests and large-scale real-corpus training have not been executed locally.)*

---

## 1. Summary of Architectural Verdict
1. **Original MINK-PRISM (`prism_classic`) is REJECTED:** Surprise-gated discrete slot memory failed delayed exact copy at chance (`1.76%`), ran `6.3×` slower due to unparallelizable sequential slot addressing, and suppressed low-surprise foundational context.
2. **Pure recurrent `KRAM` (`ms_psn`) and chunk-mean `CCSA` are REJECTED:** Both failed exact copy at chance (`2.1%–2.3%`) due to finite-state capacity limits and chunk-mean blurring.
3. **MINK-PRAXIS (PRISM-2) is SELECTED:** A 4-layer macro-block `[KRAM -> Anchor-GQA(KV) -> Anchor-GQA(SharedKV) -> KRAM]` combining:
   - Strictly causal `LowRankKeyContext` (`t-1` projected into `Q` and `K`),
   - Exact chunkwise-parallel WY `KRAM` (key-conditioned predictive delta residual),
   - Paired `Anchor(KV)` + `Anchor(SharedKV)` GQA+RoPE layers with scaled `QK-RMSNorm` and Cross-Layer Anchor Value Residuals.

## 2. Headline Verified Evidence (CPU)
- **Correctness & Causality:** **28/28 pytest checks PASS** (strict causality at `T=16..256`, chunked streaming equivalence, KRAM write/overwrite/saturation integrity, BF16 CPU stability, SHA-256 checkpoint parity, read-only MINK tokenizer integration).
- **Matched-Parameter Comparisons vs GQA Control (`~37.7K` & `~177K`):**
  - `delayed_copy`: **`1.0000`** vs `0.9912` (3 seeds)
  - `unique_associative`: **`1.0000`** vs `0.0833` (3 seeds)
  - `overwrite_last_wins`: **`0.9983`** vs `0.3021` (3 seeds)
  - `code_copy` (`path`): **`0.9997`** vs `0.7374` (3 seeds)
  - `mink_tech_lm` (`V=512`, real MINK-tokenized technical text): **`2.8555`** vs `3.3499` val loss at 300 steps (`-0.4944` nats; reaches GQA's step-300 quality in `~3×` fewer FLOPs & `~1.7×` less CPU time).
  - Sequence scaling (`d=128, T=1024`): **`5,711 tok/s` & `311.8 MB` RSS** vs GQA **`4,716 tok/s` & `558.5 MB` RSS**.
- **300M Scale Projections (Theoretical Estimates):**
  - Exact parameter match: `313,248,660` (`-0.070%` vs `313,467,904` GQA).
  - Decode KV cache cut **4.0×** (`6 KiB/tok` vs `24 KiB/tok` + `1.5 MiB` fixed KRAM).
  - Forward FLOPs/tok cut **`11.8%` at $T=4096$**, **`19.3%` at $T=8192$**, **`27.9%` at $T=16384$**.

## 3. Recommended Next Gate on MI300X Hardware
1. Verify ROCm `flash_attn_func` on `Anchor(KV)` / `Anchor(SharedKV)` and implement/verify fused Triton `chunk_kram` parity (`<1e-3` BF16 vs FP32 reference).
2. Run a **41M-parameter GPU pilot** (`configs/praxis_41m_pilot.json` vs `mink_41m_pilot_config`) on approved 48K-tokenized data at $T=4096$–$8192$, explicitly checking `distractor_heavy` and `v_res` ablation.
3. Follow the conditional token-budget roadmap (`research/token_budget_research_and_debate.md`): **15B tokens** on the currently acquired ~44.6 GB corpus post-dedup (`~1.5×` max avg epoch), scaling to **30B tokens** (`~32–46 hrs` on 1× MI300X) once clean unique deduplicated corpus reaches `>=15–20B` tokens.

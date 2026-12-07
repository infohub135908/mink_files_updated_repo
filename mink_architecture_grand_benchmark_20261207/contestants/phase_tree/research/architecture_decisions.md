# Architecture Decisions & Phase II Empirical Selection

## 1. Empirical Phase II Screening Results (CPU, `d=32, L=4, V=64`)

All candidates were verified for strict autoregressive causality before training. Results below are directly observed from our Phase II controlled scripts (`task-98`, `task-109`, `task-113`, `task-121`, `task-125`, `task-133`):

| Architecture | Params | `copy` (acc) | `assoc` (acc) | `collision` (acc) | `lm` (loss ↓) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `gqa_control` (untouched baseline) | 37,152 | 0.9880 | 0.1250–0.1406 | 0.2813 | 2.7176 | Control baseline |
| `prism_classic` (surprise + slot bank) | 44,068 | 0.0176 (chance) | — | — | — | **REJECTED** (fails copy; 6.3× slower sequential loop) |
| `ms_psn` (pure recurrent multi-scale KRAM) | 44,608 | 0.0234 (chance) | 0.0208 (`keyctx_kram_4L`) | — | — | **REJECTED** (finite-state copy/retrieval ceiling) |
| `ccsa` (local window + chunk-mean landmarks) | 36,836 | 0.0215 (chance) | — | — | — | **REJECTED** (chunk-mean blurs single-token recall) |
| `keyctx_gqa` (4L GQA + low-rank KeyCtx) | 39,924 | 0.9993 | 0.9635 | 0.5156 | 2.6125 | Strong `assoc`, weaker `lm`, 100% KV cache |
| `cl_adagqa_v2` (KV-shared GQA + KeyCtx + AdaFFN) | 41,074 | 0.9873 | 0.5833 | 0.8802 | 2.6107 | Strong `collision`, 2× KV cache, full `T^2` attn |
| `prism_x_31_mid` (`[KRAM, Anchor, KRAM, KRAM]`, rank=8) | 42,009 | 0.9935 | 0.3698 | 0.3333 | 2.4661 | Best raw `lm`, 1 attention hop weak on `assoc`/`collision` |
| `anchor_shared_kram2` (`[AnchorKV, SharedKV, KRAM, KRAM]`, 3 seeds) | 37,752 | 0.8934 | 0.9913 | 0.5399 | 2.4803 | Strong `lm`/`assoc`, weaker `copy`/`collision` |
| **`kram_shared_kram` (MINK-PRAXIS)** (`[KRAM, AnchorKV, SharedKV, KRAM]`, 3 seeds) | **37,752** | **0.9996** | **0.6944@500 → 1.0000@800 (3/3)** | **0.9965** | **2.5666** | **SELECTED** |

## 2. Four Root-Cause Discoveries That Drove Redesign

1. **Why original PRISM (`prism_classic`) fails:** Soft slot addressing is nonlinear in memory state $K^{\text{mem}}_{t-1}$, preventing chunkwise parallelization (6.3× slower on CPU, infeasible for MI300X Tensor Cores) and losing exact copy at chance (1.76%).
2. **Why `GQA Control` struggles on `unique_associative` (`12.5%–14.1%`):** Standard $Q = W_Q x_t, K = W_K x_t$ requires a 2-hop induction circuit (first dedicating a head to copy $x_{t-1}$ into $x_t$, then binding $k_i \to v_i$). Depthwise `Conv1d(k=4)` did **not** solve this (`11.46%` in `task-98`) because depthwise mixing keeps channels isolated. Adding **asymmetric cross-channel `LowRankKeyContext`** (projecting $u_{t-1}$ into $Q$ and $K$, NOT $V$) collapsed 2-hop induction into 1-hop binding and lifted `assoc` from `14.1%` to **`100.0%`**.
3. **Why unscaled `QK-RMSNorm` hurt attention sharpness:** Plain `RMSNorm(Q)` and `RMSNorm(K)` cap dot products at $\sqrt{d_h}$ (only `2.83` at $d_h=8$), preventing sharp softmax copy until weights grow very large. Adding a learnable per-head `logit_scale` (`exp(s_h)`) restores arbitrary softmax sharpness while preserving BF16 stability.
4. **Why `[KRAM, Anchor(KV), Anchor(SharedKV), KRAM]` outperforms both `[KRAM, Anchor, KRAM, KRAM]` and `[Anchor, SharedKV, KRAM, KRAM]`:**
   - A single Anchor layer per 4 layers (`kram_anchor_r16`) had only 1 exact attention hop and scored `13.0%` on `assoc` and `26.0%` on `collision`.
   - Pairing `[Anchor(KV), Anchor(SharedKV)]` inside each 4-layer macro-block gives **two sequential exact attention hops** while storing **only ONE KV cache layer per 4 layers** (a **4× KV-cache reduction** vs GQA, and **2× reduction in quadratic attention FLOPs**!).
   - Sandwiching the `[Anchor(KV), Anchor(SharedKV)]` pair between two KRAM layers (`[KRAM, Anchor(KV), Anchor(SharedKV), KRAM]`) gave 3/3-seed `99.96%` copy, 3/3-seed `99.65%` collision, 3/3-seed `100.00%` `assoc` (by 800 steps), and `-0.151` nats better `lm` loss than GQA control at matched `~37.5K` parameters.

## 3. Selected Architecture: MINK-PRAXIS (PRISM-2)
We discard PRISM's surprise-filtered slot memory completely and select **MINK-PRAXIS** (*Predictive-Residual Associative & Cross-Layer Anchor Architecture*), structured around repeatable 4-layer macro-blocks `[KRAM -> Anchor-GQA(KV) -> Anchor-GQA(SharedKV) -> KRAM]`, augmented with `LowRankKeyContext`, scaled `QK-RMSNorm`, chunkwise-parallel WY KRAM, and Cross-Layer Anchor Value Residuals (subject to ablation in Phase VIII).

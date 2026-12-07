# Phase X-A: Complete Forensic Architecture Audit (`PRAXIS-V1` & Frozen `PRAXIS-V2`)

**Audited Source Files (Read-Only):**
- [`src/operations/kram_ops.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/operations/kram_ops.py) (`RMSNorm`, `apply_rope`, `SwiGLU`, `LowRankKeyContext`, `sequential_kram`, `chunk_kram`)
- [`src/memory/praxis_blocks.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/memory/praxis_blocks.py) (`KRAMBlock`, `AnchorGQABlock`)
- [`src/model/praxis_model.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/model/praxis_model.py) (`PRAXISModel`, `PRAXISState`, `next_token_loss_chunked`)
- [`src/model/config.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/model/config.py)
- [`phase_ix/src/praxis_v2.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py) (`PRAXISV2Config`, `PRAXISV2Model`, `KRAMBlockV2`, `AnchorGQABlockV2`)
- [`src/baseline/gqa_model.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/baseline/gqa_model.py) (`GQATransformer`, `GQAAttention`)

---

## 1. Explicit Answers to All 16 Architectural Audit Questions

1. **What information does each layer write?**
   - **Layers 0–1 (`Anchor-KV` & `Anchor-SharedKV` in V2):** Exact token representations into the KV cache (from `Anchor-KV` only, using $W_k, W_v$ + `LowRankKeyContext` $\Delta k$ and RoPE) and residual attention updates $x \leftarrow x + W_o(y) + \text{SwiGLU}(\text{RMSNorm}(x))$. Only `Anchor-KV` writes KV entries; `Anchor-SharedKV` is read-only over Layer `l-1`'s KV cache.
   - **Layers 2–3 (`KRAM` in V2):** Writes rank-1 outer-product delta updates $\beta_t \hat{k}_t \otimes e_t$ into a per-head fast associative matrix memory $S_t \in \mathbb{R}^{H_q \times d_h \times d_h}$, then reads $q_t^\top S_t$, applies per-head `o_norm`, `out_gate`, `res_scale`, and `out_proj` before SwiGLU.
2. **What information can it erase?**
   - `KRAM` erases both **globally** via scalar per-head decay $\alpha_t \in (0, 1)$ (affecting all directions equally) and **selectively along key $\hat{k}_t$** via the delta-rule projection $(I - \beta_t \hat{k}_t \hat{k}_t^\top)$ applied to $\alpha_t S_{t-1}$. Note: **erase strength along $\hat{k}_t$ and write strength along $\hat{k}_t$ are tied to the exact same scalar $\beta_t$**! It cannot erase old conflicts softly without equally scaling down new commitments, nor commit gently while aggressively clearing stale subspaces.
3. **How does the model decide what to preserve?**
   - Via $\alpha_t = \sigma(W_\alpha u_t + b_\alpha)$ (initialized with $b_\alpha = 2.0 \implies \alpha_0 \approx 0.8808$) and write strength $\beta_t = \sigma(W_\beta u_t + b_\beta)$ ($b_\beta = 0.0$ in V2 vs $0.5$ in V1). Because $\alpha_0^{64} = 0.8808^{64} \approx 0.0003$, untrained KRAM forgets linearly within ~25–50 tokens unless $\alpha_t$ is pushed near $1.0$ or initialized across longer/multi-timescale horizons.
4. **Can new associations overwrite old associations incorrectly?**
   - **Yes.** When keys are correlated ($\langle \hat{k}_i, \hat{k}_j \rangle \neq 0$) or state capacity $d_h$ (`8` in tiny `d=32`, `64` in `313M`) is exceeded by distractors/records, updating with $\hat{k}_j$ subtracts component $\beta_j (\hat{k}_j^\top \hat{k}_i) v_i$ from key $i$'s stored binding AND shares one decay/write scalar $\beta_t$.
5. **Can two similar keys corrupt each other's stored values?**
   - **Yes.** Both in KRAM ($S_t$ update projects out the full span of $\hat{k}_t$) and in `Anchor-GQA` if Layer 0 has not separated representations (`distractor_64` showed high `key_abs_cos_sim` up to `0.8344` in failed runs). Because KRAM writes `v_t` as a residual over raw $\hat{k}_t$, high cosine similarity directly causes cross-talk.
6. **Does KRAM output scaling distort the residual stream?**
   - **Verified Yes (`ISSUE-01` & `ISSUE-03`).**
     - In V1: KRAM output had no `o_norm` and `res_scale=1.0`, allowing `KRAM_0` + `FFN_0` to amplify residual norm by `10.6×–32.3×` on `distractor_heavy`.
     - In V2: Per-head `RMSNorm(dh)` outputs unit-RMS vectors ($\|y\|_2 \approx \sqrt{d_h}$) **independent of whether anything matched in memory!** Multiplying by `sigmoid(out_gate.bias=0.0) = 0.5` and `res_scale=0.25` damps initial KRAM gain to `0.125×` — causing V2's **+0.11 to +0.14 nats short-context LM regression vs V1 (`ISSUE-03`)** while NOT bounding **`Anchor_0 + FFN_0`**, whose unconstrained residual blew up to **`13.9975×`** on `distractor_64` seed 1 (`phase9a_fix_comparison.csv` row 32)!
7. **Does normalization preserve the geometric relationships needed for attention?**
   - Inside `AnchorGQABlockV2`, `q_norm` and `k_norm` apply RMSNorm **after** RoPE (`d=8` or `64`), normalizing direction onto the $S^{d_h-1}$ sphere while `logit_scale.exp()` controls softmax sharpness. Removing `QK-RMSNorm` collapses retrieval completely (`0.0313` in Phase IX-I). Inside KRAM, `k = normalize(k)` preserves unit sphere needed for $(I - \beta \hat{k}\hat{k}^\top)$ stability, while `o_norm` destroys the amplitude contrast between a matched lookup and an unmatched zero lookup!
8. **Can the output gate suppress useful long-term information?**
   - **Verified Yes (`ISSUE-02`).** `KRAMBlockV2.out_gate(u)` takes **only pre-memory `u_t`**, completely blind to retrieved output `y_t`. At distance `64`, early random `y_t` noise causes AdamW to drive `out_gate(u)` near `0`, cutting off gradients into `chunk_kram` (`long_assoc_64` collapses on seed 1 to `0.0903`, vs `1.0000 / 1.0000` when `out_gate` is removed).
9. **Is `LowRankKeyContext` expressive enough?**
   - `rank=16` (`d=32`) or `128` (`d=1024`) is strictly **1-step causal ($u_{t-1}$ only)**. On 1-hop associative binding `(key, val)`, 1-step lag aligns cleanly. On 2-token key contexts like `[COND_A, key, val]` (`conditional`), $t-2$ (`COND_A`) is **invisible** to `LowRankKeyContext`, contributing directly to V1 (`5.0%`) and V2 (`29.7%`) weakness on `conditional`. Furthermore, the rank sweep (`phase9gh`) showed monotonic LM improvement up to `rank=24` at `d=32`.
10. **Is the current anchor schedule optimal?**
    - **Not for multi-hop.** `Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM` fixes Layer-0 distractor filtering vs `KRAM -> Anchor-KV -> Anchor-SharedKV -> KRAM` (`1.0000` vs `0.3090` on `distractor_20_20`), **but gives only 2 exact attention reads per 4-layer macro-block**, with the 2nd read (`Anchor-SharedKV`) locked onto Layer 0's static pre-attention KV cache!
11. **Does `SharedKV` create stale or incompatible representations?**
    - **Yes, in two ways:** (a) Representational ceiling: Layer 1 queries **Layer 0's raw pre-attention `(K_0, V_0)`**, meaning Layer 1 cannot read any **computed/retrieved representation written by Layer 0** (limiting 2-hop composition if Hop 1 happens at `pos` only inside `x_1` rather than in original keys; in `[k1->k2, k2->v]`, Hop 2 *can* read `K_0(k2)` if Layer 1's query transforms `k2`, *except* V2 gets stuck in cold gradient optimization — see Phase X-E!). (b) **CRITICAL STREAMING BUG FOUND IN THIS AUDIT (`ISSUE-05`)**: In `PRAXISModel` (`src/model/praxis_model.py:139`) AND `PRAXISV2Model` (`phase_ix/src/praxis_v2.py:283`), `v_anchor0` is stored inside `PRAXISState` across chunks! For any **`L >= 8`** model (`41M`, `313M`) with `>= 2` `Anchor-KV` layers, Chunk 2 with unequal size **crashes with `RuntimeError` shape mismatch**, and Chunk 2 with equal size **adds Chunk 1's stale `v_anchor0` to Chunk 2's tokens**!
12. **Are two attention operations within a macro-block sufficient for genuine sequential retrieval?**
    - For `2-hop` if Layer 0 resolves `k1 -> k2` and Layer 1 resolves `k2 -> v`, 2 attention reads are minimally sufficient in depth, **leaving zero headroom for `3-hop` (`k1 -> k2 -> k3 -> v`) unless KRAM handles one hop cleanly or the macro-block has >=3 exact attention hops / iterative read refinement** — and empirically BOTH `4L GQA` (4 attention layers!) AND `4L PRAXIS-V2` failed cold `two_hop` (`~34%`), showing **optimization / representation / inductive bottlenecks** beyond layer count alone!
13. **Is model depth limiting multi-hop reasoning?**
    - Partially for `3-hop` (at 4L, `Anchor` has only 2 attention layers + 2 KRAM layers), **but NOT sufficient explanation for `2-hop`**, where even `4`-layer full-attention `GQA` collapsed to chance (`35.1%`) under sparse terminal supervision!
14. **Are there numerical conditions that cause instability at large sequence lengths?**
    - In `chunk_kram`: `alpha_c` clamped at `1e-6`, `cumsum(log(alpha))` in FP32, `solve_triangular` in FP32 (`l_sys = I + A_n`), exact up to `T=257, C=64, decay_bias=-2.0` (`<1e-4`). However, if `decay_bias` becomes strongly negative across large chunks (`C >= 128`) or `T -> 8192`, `exp(g_end - g)` could approach extreme dynamic range if `alpha` nears `1e-6`; also `AnchorGQABlockV2` eagerly materializes FP32/BF16 `[B, H, T, T]` `scores` matrices (`O(T^2)` memory) and **silently ignores `backend="sdpa"` / `"flash_attn"`** (`ISSUE-07`)! Also `GQATransformer.RMSNorm` skips FP32 upcasting.
15. **Are there inefficiencies caused by Python loops or repeated tensor allocations?**
    - **Yes (`ISSUE-06`).** `chunk_kram` executes a Python `for n in range(n_chunks):` loop (`4` matmuls + list append per chunk), re-allocates `tril(ones(c,c))`, `strict_tril`, and `eye(c)` every forward call, and `AnchorGQABlockV2` rebuilds `pos`, `q_pos >= k_pos` mask tensors every call.
16. **Is the architecture genuinely more efficient than GQA when all operations are counted?**
    - **Length-dependent (Not universally faster).** Verified in Phase IX-E/J: at short `T=128..512`, `PRAXIS-V2` is **30%–43% slower on CPU** than `GQA` due to eager KRAM kernel dispatch and solve overhead; it breaks even between `T=1024` and **`T=2048` (`+12.4%` faster)** and reaches **`+42.6%` higher throughput at `T=4096`**, with **`4×` smaller inference KV cache** at `313M` (`6 KiB/tok` vs `24 KiB/tok` BF16).

---

## 2. Newly Discovered Issues Missing From the Original 10-Item Prompt List

1. **`ISSUE-05 (CRITICAL):` Multi-Macro-Block `v_anchor0` Streaming State Corruption & Crash Bug (`L >= 8`, affecting both `41M` and `313M`!)** — `PRAXISState.v_anchor0` passes Chunk 1's `[B, T_1, Hkv, dh]` tensor into Chunk 2, crashing on irregular chunk sizes and silently adding stale Chunk-1 values on equal chunk sizes whenever `layers >= 8`.
2. **`ISSUE-07 (HIGH):` `PRAXISV2Model` Silently Ignores `sdpa` & `flash_attn` Backends and Lacks Chunked CE Loss** — `AnchorGQABlockV2` hardcodes eager `[B, H, T, T]` `einsum` even when `"flash_attn"` is requested (`praxis_amd_smoke_test.py` silently ran quadratic eager math!).
3. **`ISSUE-09 (HIGH):` `LowRankKeyContext` 1-Step Horizon Blindness (`conditional`) + Static `SharedKV` Read-Only Ceiling** — 1-tap `u_{t-1}` cannot bind 2-step conditioned keys `[COND_X, key, val]` during storage or lookup; `SharedKV` cannot inspect representations computed in Layer 0's output.
4. **`ISSUE-10 (HIGH):` `unique_associative` Inert-Filler Protocol Limitation & `gen_conditional` Collision Edge Case** — Inert filler excludes all keys/values (`no adversarial decoy records`); `gen_conditional` allows `vals_a[i] == vals_b[i]`.
5. **`ISSUE-11 (MEDIUM):` `PRAXISV2Model._validate_tokens` Raises `ValueError` Instead of `TypeError` for Non-`long` Tensor** (API mismatch vs frozen V1/GQA), and `GQATransformer.RMSNorm` lacks FP32 upcasting.

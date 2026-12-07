# Phase II — Candidate Architectures & Comparative Analysis

## 1. Design Methodology
Every candidate is evaluated across 12 criteria:
1. Central mathematical idea
2. Computational pipeline
3. Expected parameter allocation (300M target)
4. Memory requirements (activation + decode state)
5. FLOPs per token (300M target at $T=4096$ and $T=8192$)
6. Asymptotic complexity
7. Backward-pass complexity
8. Sequence-length scaling
9. Expected GPU parallelism (MI300X)
10. Likely implementation bottlenecks
11. Potential learning advantages
12. Expected failure modes

All 5 candidates preserve MINK's `vocab=48,000`, tied input/output embeddings, RMSNorm, and SwiGLU conventions unless modified explicitly as part of the candidate hypothesis.

---

## 2. Candidate A: PRISM-Classic (Predictive Residual Indexed Sparse Memory)

1. **Mathematical Idea:** Direct modernization of the original PRISM proposal. A causal short-window predictor estimates $\hat{h}_t = P(h_{\le t-1})$; the residual $r_t = h_t - \hat{h}_t$ modulates a learned write gate $w_t = \sigma(W_w [h_t; r_t])$. A bounded $M$-slot key-value bank $(K^{\text{mem}}_t, V^{\text{mem}}_t) \in \mathbb{R}^{M \times d_k} \times \mathbb{R}^{M \times d_v}$ is updated by soft slot addressing $a_t = \text{softmax}(k_t^\top K^{\text{mem}}_{t-1} / \sqrt{d_k})$ and gated overwrite, then queried by $q_t$.
2. **Pipeline:** `Embed -> [RMSNorm -> CausalConv(k=4) -> Predictor + ResidualGate -> Soft Slot Memory Write/Read -> SwiGLU]^L -> Tied LM Head`.
3. **300M Parameter Allocation:** $d=1024, L=20$, slot bank $M=64$ per layer (runtime state, not weights) + predictor/slot projections $\approx 308\text{M}$.
4. **Memory Requirements:** Constant decode state $O(L \cdot M \cdot d)$ (~5 MiB at $M=64, L=20$), **but** training activation memory must store $M$-slot states across all $T$ steps ($O(B \cdot L \cdot T \cdot M \cdot d)$) unless recomputed.
5. **FLOPs/token (300M):** Linear GEMMs $\approx 510\text{M}$ + slot addressing/update $O(L \cdot M \cdot d) \approx 5\text{M}$ (modest FLOPs, high sequential overhead).
6. **Asymptotic Complexity:** $O(T \cdot M \cdot d)$ time, $O(M \cdot d)$ decode memory.
7. **Backward Complexity:** $O(T \cdot M \cdot d)$ **sequential through $T$** (BPTT through slot states cannot be parallelized across $T$ as a standard associative scan because soft slot-content addressing is nonlinear in $K^{\text{mem}}_{t-1}$!).
8. **Sequence Scaling:** Linear in FLOPs, **strictly sequential $O(T)$ critical path** in training.
9. **GPU Parallelism (MI300X):** **Poor.** Nonlinear state-dependent addressing prevents parallel prefix scan / chunkwise WY; forces tiny sequential matmuls (`M x d`) that starve MI300X Matrix Cores.
10. **Bottlenecks:** Sequential BPTT latency; activation checkpointing needed per chunk; Python/kernel-launch overhead.
11. **Learning Advantages:** Explicit surprise-weighted retention testbed.
12. **Failure Modes:** (a) Slot interference/collapse when $T \gg M$; (b) surprise gate suppresses predictable-yet-crucial code declarations; (c) vanishing/noisy gradients through soft overwrite chains.

---

## 3. Candidate B: MS-PSN (Multi-Scale Predictive State Network — Pure Recurrent)

1. **Mathematical Idea:** Attention-free multi-timescale key-residual associative state. Every block applies a causal depthwise conv (`k=4`) to prime local syntax/induction, then updates $H$ matrix states $S_t^{(h)} \in \mathbb{R}^{d_k \times d_v}$ partitioned into fast-decay ($\tau_{\text{fast}}$) and slow-decay ($\tau_{\text{slow}}$) heads via the key-conditioned predictive residual $e_t = v_t - (S_{t-1}^{(h)})^\top \hat{k}_t$, gated by $\beta_t$ and read by $\hat{q}_t$.
2. **Pipeline:** `Embed -> [RMSNorm -> CausalConv(k=4) -> Multi-Timescale KRAM (chunkwise WY) -> Sigmoid Output Gate -> SwiGLU]^L -> Tied LM Head`.
3. **300M Parameter Allocation:** $d=1024, L=24, H=16, d_h=64$, SwiGLU `ffn=2731` $\approx 313\text{M}$.
4. **Memory Requirements:** Constant decode state $O(L \cdot H \cdot d_h^2)$ (~3 MiB BF16 regardless of $T$!). Chunked training activations $O(B \cdot L \cdot (T/C) \cdot H \cdot d_h^2)$.
5. **FLOPs/token (300M):** Linear projections + SwiGLU $\approx 545\text{M}$ + chunkwise delta intra/inter-chunk $\approx 32\text{M}$ ($T$-independent!). Total $\approx 577\text{M}$ fwd (vs `828M` GQA at $T=4096$, `1,030M` at $T=8192$).
6. **Asymptotic Complexity:** $O(T \cdot d \cdot d_h + T \cdot d^2)$ time, $O(L d d_h)$ decode memory.
7. **Backward Complexity:** Chunkwise-parallel GEMMs ($O(T/C)$ inter-chunk depth).
8. **Sequence Scaling:** Linear $O(T)$ in compute and activation memory.
9. **GPU Parallelism (MI300X):** High inside chunks (`C=64`), moderate across chunks; requires custom Triton/CK chunkwise kernel to match FlashAttention-2 utilization.
10. **Bottlenecks:** Finite $d_h \times d_h$ rank per head limits exact capacity to $\le d_h$ orthogonal items before superposition noise grows.
11. **Learning Advantages:** Strong 1-hop induction via conv priming; constant decode RAM; linear long-context prefill.
12. **Failure Modes:** Exact delayed-copy / multi-needle retrieval degrades once concurrent stored items exceed head capacity $d_h$ (Jelassi et al. ceiling).

---

## 4. Candidate C: CCSA (Chunk-Compressed Sparse Anchor Attention — Pure Attention)

1. **Mathematical Idea:** Recurrence-free efficient attention. Most layers use causal short conv (`k=4`) + sliding-window GQA ($W=256$ at 300M) augmented with strictly causal **chunk-compressed landmark KV** (each completed chunk of $C$ tokens emits 1 mean/attention-pooled KV pair visible to later chunks). Cross-layer value residuals (`V_l += \lambda_l V_0`) preserve early token representations.
2. **Pipeline:** `Embed -> [RMSNorm -> CausalConv(k=4) -> Local Window + Completed Landmark GQA (QK-Norm) -> Value Residual -> SwiGLU]^L -> Tied LM Head`.
3. **300M Parameter Allocation:** $d=1024, L=24, H_q=16, H_{kv}=4$, landmark projector + `ffn=2731` $\approx 314\text{M}$.
4. **Memory Requirements:** KV cache $O(L \cdot H_{kv} \cdot (W + T/C) \cdot d_h)$ — ~4–8× smaller than full GQA at $T=8192$ when $W=256, C=32$.
5. **FLOPs/token (300M, $T=8192$):** Attention drops from $403\text{M}$/tok to $\approx 25\text{M}$/tok ($W=256, C=32$). Total fwd $\approx 555\text{M}$/tok.
6. **Asymptotic Complexity:** $O(T \cdot (W + T/C) \cdot d)$.
7. **Backward Complexity:** Same as forward; standard FlashAttention/SDPA with custom block-causal mask.
8. **Sequence Scaling:** Still mildly quadratic $O(T^2/C)$ at ultra-long $T$, near-linear for $T \le 32\text{K}$.
9. **GPU Parallelism (MI300X):** Very high — uses dense FlashAttention/SDPA over contiguous local + landmark KV tensors.
10. **Bottlenecks:** Chunk-mean compression blurs single-token rare identifiers (e.g., `0x7f3a...`) stored outside the local window $W$.
11. **Learning Advantages:** Pure softmax stability; easy ROCm kernel support; preserves exact local syntax.
12. **Failure Modes:** Long-distance single-needle associative retrieval (`query_distance >> W`) degrades when compressed into chunk summaries.

---

## 5. Candidate D: PRISM-X (Conv-Primed Key-Residual Delta State + Sparse Exact QK-Norm GQA Anchors + Value Residual)

1. **Mathematical Idea:** Re-engineers PRISM from first principles by uniting three complementary mechanisms:
   - **Local Induction Priming:** Every block begins its mixer with a lightweight **causal depthwise short convolution (`k=4`)**, collapsing 2-hop induction circuits (`k_i` followed by `v_i`) into 1-hop associative bindings at `<1%` FLOPs.
   - **Key-Residual Associative Memory (KRAM, 3/4 of layers):** Replaces PRISM's broken slot bank with chunkwise-parallel **delta-rule matrix memory** $e_t = v_t - S_{t-1}^\top \hat{k}_t$, where the update residual is *exact prediction error conditioned on key $\hat{k}_t$*, with L2-normalized Q/K, learnable decay $\alpha_t \in (0,1)$, write gate $\beta_t \in (0,1)$, and output gate $g_t = \sigma(W_g x_t)$.
   - **Exact QK-Norm GQA Anchors + Cross-Layer Value Residuals (1/4 of layers):** Periodically inserts exact causal GQA+RoPE layers with **QK-RMSNorm** (preventing logit spikes in BF16), **Cross-Layer Value Residual** (`V_l += \lambda_l V_{\text{first}}`), and **head-wise sigmoid output gating** (eliminating attention sinks).
2. **Pipeline:** `Embed -> [3x (Conv + Chunkwise KRAM + SwiGLU) -> 1x (Conv + QK-Norm GQA Anchor + ValueRes + SwiGLU)]^(L/4) -> Tied LM Head`.
3. **300M Parameter Allocation:** $d=1024, L=24$ (18 KRAM + 6 GQA Anchor), `H=16, d_h=64` (Anchor `H_kv=4`), `ffn=2688` (adjusted for conv/gate params) $\approx 313\text{M}$ (within `<0.5%` of 313.5M control).
4. **Memory Requirements:** **4× smaller KV cache** than GQA (`6 KiB/token` vs `24 KiB/token`) + fixed `2.25 MiB` KRAM state across all 18 delta layers. At $T=8192$: `48 MiB` KV vs `192 MiB` GQA.
5. **FLOPs/token (300M):** At $T=4096$: $\approx 605\text{M}$ fwd (vs `828M` GQA, **-27%**). At $T=8192$: $\approx 655\text{M}$ fwd (vs `1,030M` GQA, **-36%**). At $T=32768$: **-66%**.
6. **Asymptotic Complexity:** $O(T d^2 + \frac{1}{4} T^2 d)$ — 4× lower quadratic coefficient than GQA.
7. **Backward Complexity:** Chunkwise-parallel GEMMs on KRAM + FlashAttention-2 on the 6 Anchor layers.
8. **Sequence Scaling:** Dominant linear scaling through $T=16\text{K}$ before 1/4-density attention becomes noticeable.
9. **GPU Parallelism (MI300X):** High — Anchor layers use native ROCm FlashAttention-2; KRAM layers use batched chunkwise Tensor Core GEMMs (`C=64`).
10. **Bottlenecks:** Needs a clean Triton/ROCm chunkwise KRAM kernel for full MI300X speedup (though mathematically equivalent to sequential recurrence and executable in pure PyTorch chunked GEMMs on CPU/GPU for validation).
11. **Learning Advantages:** Fixes GQA's weak `unique_associative` induction via conv priming; fixes CPR/DeltaNet's exact-copy ceiling via Anchor GQA layers; prevents depth collapse via Value Residuals & output gating.
12. **Failure Modes:** Suboptimal anchor ratio (e.g. too few anchors) could hurt multi-needle recall; poorly initialized decay/gate schedules could bottleneck early gradient flow across KRAM layers.

---

## 6. Candidate E: CL-AdaGQA (Cross-Layer KV-Shared & Token-Adaptive GQA Transformer)

1. **Mathematical Idea:** Pure attention architecture minimizing KV cache and FFN waste without introducing any recurrence:
   - **Cross-Layer KV Sharing (CLA-3):** 1/3 of layers (8 of 24) compute and cache fresh RoPE K,V; the intermediate 2/3 layers compute fresh Q and attend to the most recent anchor layer's K,V (cutting KV cache and K/V projection FLOPs by 3×).
   - **Causal Short Conv (`k=4`) + QK-Norm + Output Gate** on every attention block for fast induction and BF16 stability.
   - **Strictly Causal Token-Adaptive Dual-Branch FFN:** Splits FFN into a dense core (`hidden = 1536`) always active + a secondary expansion (`hidden = 1195`) modulated by a causal token difficulty gate $\gamma_t = \sigma(W_d x_t)$ (with optional hard threshold / sparse channel mask at inference).
2. **Pipeline:** `Embed -> [RMSNorm -> Conv(k=4) -> QK-Norm GQA (fresh or shared KV) -> Adaptive SwiGLU]^L -> Tied LM Head`.
3. **300M Parameter Allocation:** $d=1024, L=24$, 8 KV-producing layers + 16 KV-sharing layers, `ffn_core + ffn_exp = 2731` $\approx 309\text{M}$.
4. **Memory Requirements:** **3× smaller KV cache** than GQA (`8 KiB/token` vs `24 KiB/token`).
5. **FLOPs/token (300M):** Dense `T^2` attention FLOPs remain identical to GQA (`O(L T^2 d)`), unless local windowing is added to shared layers; saves K/V projection FLOPs (~5% total) and soft/sparse FFN branch FLOPs if hard-gated.
6. **Asymptotic Complexity:** $O(T^2 d)$ prefill, $O(\frac{1}{3} L T d_h H_{kv})$ decode cache.
7. **Backward Complexity:** Standard FlashAttention-2 backward; shared KV receives summed gradients from 3 query layers.
8. **Sequence Scaling:** Still fully quadratic $O(T^2)$ in prefill FLOPs.
9. **GPU Parallelism (MI300X):** Maximum — 100% native FlashAttention-2 + GEMMs, zero custom recurrent kernels required.
10. **Bottlenecks:** Quadratic prefill FLOPs unchanged; soft causal FFN gating saves zero GEMM FLOPs during training unless routed at block/expert granularity.
11. **Learning Advantages:** Zero recurrent approximation error; strong induction via conv priming; 3× decode KV reduction.
12. **Failure Modes:** Shared KV layers may over-specialize to the anchor layer's subspace; still pays full $O(L T^2 d)$ prefill FLOPs at 8K–32K.

---

## 7. Next Step: Controlled Phase II Empirical Screening
Theoretical analysis narrows the field toward **D (PRISM-X)** and **E (CL-AdaGQA)**, while **A (PRISM-Classic)**, **B (MS-PSN)**, and **C (CCSA)** test pure surprise-slot, pure recurrent, and pure compressed-attention hypotheses. Rather than selecting solely on theory, we execute a parameter-matched Phase II CPU screening bake-off across all 5 candidates plus the GQA control on `delayed_copy`, `unique_associative`, `overwrite_last_wins`, and `synthetic_lm`.

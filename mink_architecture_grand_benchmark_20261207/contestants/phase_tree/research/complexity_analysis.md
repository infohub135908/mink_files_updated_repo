# Complexity & Hardware-Aware Analysis (300M Scale, T = 4K..32K)

## 1. Per-Layer Exact Parameter & FLOP Breakdown (`d=1024, Hq=16, Hkv=4, dh=64, r=128`)

Let linear matmul FLOPs be counted as $2 \times \text{MACs}$ (forward), and backward = $2 \times$ forward ($6 \times \text{MACs}$ total fwd+bwd).

### A. Control: `GQA-313M` (`L=24`, `ffn=2731`)
- Attention linear weights/layer: $d^2 + 2 d (d/4) + d^2 = 2.5 d^2 = 2.621\text{M}$ params $\to 5.243\text{M}$ FLOPs/tok.
- SwiGLU weights/layer: $3 d \cdot 2731 = 8.390\text{M}$ params $\to 16.779\text{M}$ FLOPs/tok.
- Quadratic attention (`Q@K^T` + `P@V`, causal $1/2$ factor): $2 \cdot (T/2) \cdot 2 d = 2 T d$ FLOPs/tok/layer ($= 2{,}048 T$ FLOPs/tok/layer).
- **Total 24 layers + Tied Head (`49.15M`):**
  - Linear fwd FLOPs/tok: $24 \times 22.022\text{M} + 2 \cdot 48000 \cdot 1024 = 528.53\text{M} + 98.30\text{M} = \mathbf{626.83\text{M}}$ FLOPs/tok.
  - Attention fwd FLOPs/tok: $24 \times 2{,}048 T = \mathbf{49{,}152 T}$ FLOPs/tok (`201.3M` at $T=4096$, `402.7M` at $T=8192$, `1,610.6M` at $T=32768$).

### B. Redesign: `MINK-PRAXIS 313M` (`L=24`: 12 KRAM, 6 Anchor-KV, 6 Anchor-SharedKV; `ffn=2400`, `r=128`)
1. **KRAM layer (12 layers):**
   - Linear weights: `qkv` ($3d^2$) + `out` ($d^2$) + `ctx` ($3dr$) + `decay/write` ($2dH_q$) + `SwiGLU` ($3d \cdot 2400$) $= 4.0 + 0.375 + 0.031 + 7.031 = 11.437\text{M}$ params $\to 22.87\text{M}$ linear FLOPs/tok.
   - Chunkwise WY KRAM ($C=64$, $d_h=64$):
     - $A = (\beta K) K^\top$: $2 C d_h H_q = 2 \cdot 64 \cdot 1024 = 0.131\text{M}$ FLOPs/tok.
     - Triangular solves $(I+A)^{-1} (\dots)$ ($U$ and $W$): $2 \cdot (C \cdot d_h) \cdot H_q = 0.131\text{M}$ FLOPs/tok.
     - $W S_n$, intra $Q K^\top \tilde{V}$, inter $Q S_n$, state update $K^\top \tilde{V}$: $\approx 6 d_h H_q \cdot (1 + C/d_h) \approx 0.79\text{M}$ FLOPs/tok.
     - Total KRAM recurrence FLOPs/tok/layer $\approx \mathbf{1.05\text{M}}$ ($T$-independent!).
   - **Total KRAM fwd FLOPs/tok/layer $\approx 23.92\text{M}$** ($T$-independent).
2. **Anchor-KV layer (6 layers):**
   - Linear weights: `Q` ($d^2$) + `K,V` ($0.5d^2$) + `O` ($d^2$) + `ctx` ($2.25dr$) + `SwiGLU` ($7.031\text{M}$) $= 9.95\text{M}$ params $\to 19.90\text{M}$ linear FLOPs/tok.
   - Causal attention FLOPs/tok/layer: $2 T d = 2{,}048 T$.
3. **Anchor-SharedKV layer (6 layers):**
   - Linear weights: `Q` ($d^2$) + `O` ($d^2$) + `ctx` ($2dr$) + `SwiGLU` ($7.031\text{M}$) $= 9.39\text{M}$ params $\to 18.78\text{M}$ linear FLOPs/tok.
   - Causal attention FLOPs/tok/layer: $2 T d = 2{,}048 T$.

### C. Head-to-Head Theoretical Comparison (300M Scale, Exact `profiling.py` Formula)

| Metric (Theoretical Estimate) | `GQA-313M` Control | `MINK-PRAXIS 313M` | Change |
|---|---:|---:|---|
| Exact Parameters | 313,467,904 | 313,248,660 | `-0.07%` (matched) |
| **Total Fwd FLOPs/tok ($T=2048$)** | **727.50M** | **680.17M** | **-6.5%** |
| **Total Fwd FLOPs/tok ($T=4096$)** | **828.16M** | **730.50M** | **-11.8%** |
| **Total Fwd FLOPs/tok ($T=8192$)** | **1,029.49M** | **831.16M** | **-19.3%** |
| **Total Fwd FLOPs/tok ($T=16384$)** | **1,432.14M** | **1,032.49M** | **-27.9%** |
| Decode KV-Cache / token (BF16) | 24,576 B (24 KiB) | **6,144 B (6 KiB)** | **4.0× smaller** |
| Decode Constant Recurrent State (BF16) | 0 | 1.50 MiB total (`12*16*64*64*2B`) | Fixed O(1) |
| Decode Total State at $T=8192$ | 192.0 MiB | **49.5 MiB** | **3.88× smaller** |
| Decode Total State at $T=32768$ | 768.0 MiB | **193.5 MiB** | **3.97× smaller** |
| Optimizer States (AdamW fp32 m+v+master) | 3.76 GB (12 B/param) | 3.76 GB (12 B/param) | Matched |

## 2. Hardware-Aware Design Notes (AMD Instinct MI300X Target)

**Important Separation:** All runtime/memory measurements in this research were executed on CPU (`i7-10700`, 8 GB DDR4). MI300X behavior below is a **hardware-aware design plan / theoretical estimate**, NOT GPU validation:

1. **Zero irregular indexing:** Unlike PRISM-Classic or token-level sparse attention, MINK-PRAXIS uses **100% static-shape batched tensors**.
2. **ROCm FlashAttention-2 on Anchor Layers:** All 12 Anchor/SharedKV layers map directly to `flash_attn_func(q, k, v, causal=True)` with `head_dim=64`, `Hq=16, Hkv=4` (GQA group 4) in BF16. Note: `SharedKV` layers pass the cached $(K, V)$ from the preceding Anchor-KV layer directly into FlashAttention without re-projecting or duplicating HBM copies (`K, V` stay `[B, T, Hkv, dh]`).
3. **Chunkwise KRAM on MI300X:** With $C=64$ and $d_h=64$, `A` is `[B, H, N_c, 64, 64]` — fitting entirely inside MI300X LDS / registers in a fused Triton/CK kernel (`solve_triangular` on $64\times 64$ unitriangular matrix or forward substitution in shared memory), avoiding HBM round-trips of `[B, T, H, d_h, d_h]` states!
4. **BF16 Mixed-Precision Stability:**
   - `log(alpha)` and `cumsum` in `chunk_kram` MUST run in FP32 (`torch.float32`) before casting back to BF16 to prevent cumulative decay drift across chunks.
   - `RMSNorm` and `QK-RMSNorm` run variance reduction in FP32 (standard ROCm practice).
   - Vocab-chunked cross-entropy (`chunk_size=4096`, validated in Problem 3) keeps logits activation memory under ~64–128 MB instead of 1.57 GB at `T=8192, V=48000`.
5. **Activation Checkpointing:** Checkpointing at macro-block boundaries (every 4 layers) stores only `[B, T, d]` inputs + inter-chunk KRAM checkpoints (`N_c = T/64`), keeping 300M training well within a single MI300X's 192 GB HBM3 even at large batch sizes and $T=8192$–$16384$.

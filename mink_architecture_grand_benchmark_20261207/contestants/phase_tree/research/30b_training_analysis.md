# 30B-Token Computational Analysis & Hardware Deployment Plan (300M Scale)

> **Epistemic Tagging:** All MI300X timings, utilization (MFU), and activation memory figures below are **theoretical engineering estimates** derived from exact tensor dimensions and AMD's published MI300X specifications (192 GB HBM3, 5.3 TB/s peak bandwidth, 1.3 PFLOP/s peak BF16). They are NOT empirical GPU measurements.

## 1. Exact Model Sizes Compared
- **`GQA-313M` Control:** `313,467,904` parameters (`V=48,000, d=1024, L=24, Hq=16, Hkv=4, ffn=2731, T_max=8192`).
- **`MINK-PRAXIS 313M`:** `313,248,660` parameters (`V=48,000, d=1024, L=24 [6 macro-blocks], Hq=16, Hkv=4, ffn=2400, ctx_rank=128, C=64`).

## 2. 30B-Token FLOP Budget (Exact Analytical Model)
Using $2 \times \text{MACs}$ for forward, $3 \times \text{fwd}$ for standard forward+backward, and $4 \times \text{fwd}$ when full macro-block activation checkpointing recomputes forward activations during backward:

| Context Length $T$ | Model | Fwd FLOPs / tok | Total 30B FLOPs (3×, no ckpt) | Total 30B FLOPs (4×, w/ ckpt) | FLOP Savings vs GQA |
|---:|---|---:|---:|---:|---:|
| **2,048** | GQA-313M | 727.50M | 0.0655 ZFLOPs | 0.0873 ZFLOPs | — |
| **2,048** | **MINK-PRAXIS** | **680.17M** | **0.0612 ZFLOPs** | **0.0816 ZFLOPs** | **-6.5%** |
| **4,096** | GQA-313M | 828.16M | 0.0745 ZFLOPs | 0.0994 ZFLOPs | — |
| **4,096** | **MINK-PRAXIS** | **730.50M** | **0.0657 ZFLOPs** | **0.0877 ZFLOPs** | **-11.8%** |
| **8,192** | GQA-313M | 1,029.49M | 0.0927 ZFLOPs | 0.1235 ZFLOPs | — |
| **8,192** | **MINK-PRAXIS** | **831.16M** | **0.0748 ZFLOPs** | **0.0997 ZFLOPs** | **-19.3%** |
| **16,384** | GQA-313M | 1,432.14M | 0.1289 ZFLOPs | 0.1719 ZFLOPs | — |
| **16,384** | **MINK-PRAXIS** | **1,032.49M** | **0.0929 ZFLOPs** | **0.1239 ZFLOPs** | **-27.9%** |

*(Note: Naive $6ND$ gives $0.0564\text{ ZFLOPs}$, which significantly undercounts true FLOPs at $T \ge 4096$ and $V=48{,}000$.)*

## 3. Memory Footprint Breakdown (Single AMD MI300X, 192 GB HBM3, BF16 Mixed Precision)

1. **Weights (BF16, 2 B/param):** `0.626 GB` (both models).
2. **AdamW Optimizer + FP32 Master Weights (standard mixed precision: 4B master + 4B $m$ + 4B $v$ = 12 B/param, plus 2 B/param BF16 grad = 14 B/param):**
   - `313.25M × 14 B = 4.39 GB` (identical within 0.1% to GQA).
   - *(Optional BF16-optimizer/8-bit AdamW cuts this to ~2.2 GB, though FP32 moments are recommended for stability at 30B tokens.)*
3. **Logits & Cross-Entropy Memory (at micro-batch $B_m=8, T=8192, V=48{,}000$):**
   - Naive full logits: $8 \times 8192 \times 48000 \times 2\text{ B} = 6.29\text{ GB}$ (+ ~12 GB fp32 log_softmax/grad = **~18.9 GB**!).
   - With **vocab-chunked cross-entropy (`chunk=4096`)**: peak logits buffer drops to $8 \times 8192 \times 4096 \times 2\text{ B} \approx \mathbf{0.54\text{ GB}}$ (**~12× reduction**).
4. **Transformer / PRAXIS Layer Activations (per micro-batch $B_m=8, T=8192$, BF16):**
   - **With macro-block activation checkpointing** (checkpoint every 4 layers = 6 checkpoints):
     - Checkpoint boundary inputs: $6 \times 8 \times 8192 \times 1024 \times 2\text{ B} = 0.81\text{ GB}$.
     - Inter-chunk KRAM states (12 layers, $N_c=128$, `[8, 16, 128, 64, 64]` BF16, or recomputed inside macro-block): $\le 1.6\text{ GB}$ recomputed per macro-block!
     - **Total resident training memory ($B_m=8, T=8192$):** `~0.63 GB weights + 4.39 GB opt/grad + 0.54 GB chunked-loss + ~4 GB peak macro-block activations` $\approx \mathbf{9.6\text{ GB}}$ out of **192 GB HBM3**!
     - Because resident memory is under 10 GB at $B_m=8$, a single MI300X can easily scale micro-batch to $B_m=32$ or $64$ (global batch $0.5\text{M}$–$1\text{M}$ tokens with 1–2 grad-accum steps), maximizing Matrix Core occupancy!
5. **Decode / Evaluation State Memory:**
   - GQA-313M: `24 KiB/token` (`192 MiB` at $T=8192$, `768 MiB` at $T=32768$ per sequence).
   - **MINK-PRAXIS-313M:** `6 KiB/token` + `1.5 MiB` fixed KRAM (`49.5 MiB` at $T=8192$, `193.5 MiB` at $T=32768$ — **~4× larger batch concurrency during RL/agentic evaluation!**).

## 4. Theoretical MI300X Wall-Clock Estimates for 30B Tokens (Single GPU)

Assuming 1× MI300X (1.3 PFLOP/s peak BF16):
- **Conservative MFU (35% — realistic early PyTorch/Triton baseline without full custom CK fusion, 3× FLOPs):**
  - $T=4096$: GQA `45.5 hrs` vs **MINK-PRAXIS `40.1 hrs`**
  - $T=8192$: GQA `56.6 hrs` vs **MINK-PRAXIS `45.7 hrs`**
  - $T=16384$: GQA `78.7 hrs` vs **MINK-PRAXIS `56.7 hrs`**
- **Well-Optimized MFU (50% — fused Triton chunk-KRAM + FlashAttention-2 CK, 3× FLOPs):**
  - $T=4096$: GQA `31.9 hrs` vs **MINK-PRAXIS `28.1 hrs`**
  - $T=8192$: GQA `39.6 hrs` vs **MINK-PRAXIS `32.0 hrs`**
  - $T=16384$: GQA `55.1 hrs` vs **MINK-PRAXIS `39.7 hrs`**
- **With Activation Checkpointing (4× FLOPs, e.g., at $T=16384$ or huge micro-batches):** Multiply times above by `1.33×` (e.g., $T=8192$ @ 45% MFU $\approx 47.4\text{ hrs}$ for PRAXIS vs $58.7\text{ hrs}$ for GQA).

## 5. Data-Loading & Optimizer Cost Constraints
- At 50% MFU (`~650 TFLOP/s` sustained) and $T=8192$ (`~2.49 GFLOP/tok` fwd+bwd), throughput is **~261,000 tokens/sec** (`~22.6B tokens/day`).
- Data loader demand: `261K tokens/sec × 2 bytes (uint16/uint32 packed shards)` = **~0.52–1.04 MB/sec** — trivially satisfied by pre-tokenized memory-mapped `TokenShardWriter` shards on NVMe/SSD with 2–4 prefetch workers.
- **Unresolved GPU Risks Requiring Actual Hardware Validation:**
  1. Custom fused Triton/CK kernel for `chunk_kram` (`C=64`) on ROCm: un-fused PyTorch `solve_triangular` on GPU launches many small kernels and may achieve lower MFU than FlashAttention-2 until fused!
  2. `SharedKV` layers passing cached `(K, V)` into ROCm `flash_attn_func` must verify zero extra HBM copy and backward gradient accumulation parity across both query layers.
  3. BF16 stability over >10K steps at 300M scale must be checked on MI300X before committing to a full 30B-token run.

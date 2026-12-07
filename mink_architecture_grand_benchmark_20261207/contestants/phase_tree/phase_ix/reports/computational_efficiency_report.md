# Phase IX-J: Computational Efficiency & Module Bottleneck Report

**Data Sources:**
- [`phase9j_module_bottlenecks.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9j_module_bottlenecks.csv) (solo CPU profiler, `d=128`, `B=2`, `T=256` & `T=1024`, median of 6 runs after 2 warmup runs)
- [`phase9e_long_context_rss.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9e_long_context_rss.csv) (`B=1, d=64, 4L` end-to-end forward+backward scaling from `T=512` to `T=4096`)
- [`phase9e_5m_benchmark.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9e_5m_benchmark.csv) (`~4.6M`-param CPU throughput benchmark)

---

## 1. Per-Module Latency Breakdown (`phase9j_module_bottlenecks.csv`, `d=128, B=2`)

| Module / Component | `T=256` Fwd (ms) | `T=256` Bwd (ms) | `T=256` Total (ms) | `T=1024` Fwd (ms) | `T=1024` Bwd (ms) | `T=1024` Total (ms) | `T=1024 / T=256` Scaling |
|---|---:|---:|---:|---:|---:|---:|---:|
| `blk0_anchor_kv` | `3.87` | `4.29` | `8.16` | `37.77` | `63.52` | `101.29` | `12.41×` (quadratic) |
| `blk1_anchor_shared` | `3.10` | `3.61` | `6.71` | `37.17` | `49.55` | `86.73` | `12.93×` (quadratic) |
| **`blk2_kram`** | `5.30` | `9.75` | `15.06` | `19.73` | `37.90` | **`57.63`** | **`3.83×` (linear)** |
| **`blk3_kram`** | `6.23` | `11.36` | `17.59` | `19.99` | `37.49` | **`57.48`** | **`3.27×` (linear)** |
| `ctrl_gqa_block` (`SDPA math`) | `4.10` | `4.83` | `8.93` | `29.79` | `41.73` | `71.52` | `8.01×` (quadratic) |
| `sub_key_ctx` (`norm1 + ctx`) | `0.32` | `0.59` | `0.92` | `0.49` | `0.99` | `1.48` | `1.61×` |
| `sub_swiglu_kram` | `0.33` | `0.73` | `1.06` | `0.99` | `2.13` | `3.12` | `2.94×` |
| `sub_swiglu_anchor` | `0.33` | `0.72` | `1.05` | `0.98` | `2.15` | `3.13` | `2.98×` |
| `sub_lm_head_v512` | `0.30` | `0.68` | `0.97` | `0.76` | `2.14` | `2.90` | `2.99×` |
| **`sub_lm_head_v48k`** | `16.01` | `77.65` | **`93.66`** | `71.47` | `318.05` | **`389.53`** | `4.16×` |
| `full_praxis_v2_4L` (`V=512`) | `21.73` | `31.36` | `53.10` | `131.65` | `220.83` | `352.48` | `6.64×` |
| `full_gqa_4L` (`V=512`) | `15.49` | `17.00` | `32.49` | `148.34` | `169.97` | `318.31` | `9.80×` |

**Three Structural Bottlenecks Identified:**
1. **Un-fused KRAM Python Chunk Loop Dominates Short `T`:** At `T=256`, `blk2_kram` (`15.06 ms`) and `blk3_kram` (`17.59 ms`) take `~2×` longer than `ctrl_gqa_block` (`8.93 ms`). By `T=1024`, linear `O(T)` scaling flips this completely: each KRAM block (`57.5–57.6 ms`) is already **`19.5%` faster than `ctrl_gqa_block` (`71.52 ms`)**. Notice backward pass is `~64–66%` of KRAM's time because PyTorch differentiates through explicit per-chunk triangular solves.
2. **Eager Attention Materialization in `AnchorGQABlockV2`:** At `T=1024`, `blk0_anchor_kv` (`101.29 ms`) and `blk1_anchor_shared` (`86.73 ms`) are slower than `ctrl_gqa_block` (`71.52 ms`), because `AnchorGQABlockV2` builds an explicit `[B, H, T, T]` `scores` tensor with `logit_scale.exp()` instead of calling FlashAttention/SDPA. On MI300X, replacing eager `einsum` with FlashAttention2/AOTriton fused attention (passing custom scale `softmax_scale = logit_scale / sqrt(d_h)` or absorbed scaling) will eliminate both `T^2` SRAM-HBM traffic and the overhead vs standard GQA.
3. **`48K` Vocabulary LM Head Dominates Small Models:** At `d=128, T=1024, V=48,000`, `sub_lm_head_v48k` (`389.53 ms`, `318 ms` in backward!) exceeds the entire 4-layer `full_praxis_v2_4L` body (`352.48 ms`). For `313M` (`d=1024`), chunked/fused cross-entropy (avoiding materializing `[B*T, 48000]` FP32 logits) is high-leverage memory-bandwidth optimization.

---

## 2. Empirical End-to-End Crossover: `T=512 -> T=4096` (`phase9e_long_context_rss.csv`)

Measured solo on CPU (`d=64, 4L, B=1, V=512`):

| `seq_len` | Model | Fwd (ms) | Bwd (ms) | Total (ms) | Train Throughput (`tok/s`) | Speedup vs GQA | Process RSS (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `512` | `gqa` | `19.3` | `20.2` | `39.4` | `12,986.2` | `1.00×` | `375.9` |
| `512` | `praxis_v1` | `27.4` | `39.9` | `67.3` | `7,608.2` | `0.59×` | `375.9` |
| `512` | `praxis_v2` | `20.7` | `35.4` | `56.1` | `9,127.2` | `0.70×` | `374.0` |
| `1024` | `gqa` | `56.7` | `72.6` | `129.3` | `7,919.7` | `1.00×` | `458.1` |
| `1024` | `praxis_v1` | `66.4` | `90.3` | `156.7` | `6,535.6` | `0.83×` | `458.5` |
| `1024` | `praxis_v2` | `62.7` | `89.4` | `152.1` | `6,732.9` | `0.85×` | `465.7` |
| **`2048`** | `gqa` | `222.0` | `328.9` | `551.0` | `3,717.2` | `1.00×` | `597.7` |
| **`2048`** | `praxis_v1` | `202.2` | `350.0` | `552.3` | `3,708.4` | `1.00×` | `562.4` |
| **`2048`** | **`praxis_v2`** | `186.1` | `304.3` | **`490.4`** | **`4,176.5`** | **`1.12×`** | `550.5` |
| **`4096`** | `gqa` | `1265.3` | `1551.0` | `2816.4` | `1,454.4` | `1.00×` | `1170.7` |
| **`4096`** | `praxis_v1` | `716.2` | `1291.9` | `2008.1` | `2,039.7` | `1.40×` | `405.5`* |
| **`4096`** | **`praxis_v2`** | `721.3` | `1253.5` | **`1974.9`** | **`2,074.1`** | **`1.43×`** | `1149.1` |

*\*Note on RSS measurement:* On Windows 11 under low physical headroom (~8 GB total), `psutil.Process().memory_info().rss` reflects OS working-set trimming/compression between calls (explaining negative `rss_delta_mb` transitions such as `praxis_v1` `T=4096` trimming to `405.5 MB`), rather than guaranteed allocator peak memory.

**Verified Conclusion:** On real CPU wall-clock training throughput, `PRAXIS-V2` crosses over and **beats `GQA+RoPE` starting at `T=2048` (`+12.4%` throughput) and widens the lead at `T=4096` (`+42.6%` throughput, `2074.1` vs `1454.4 tok/s`)**, while being slower below `T=1024` (`0.70×` at `T=512`, `0.69×` on 5M short-`T=128` runs in `phase9e_5m_benchmark.csv`).

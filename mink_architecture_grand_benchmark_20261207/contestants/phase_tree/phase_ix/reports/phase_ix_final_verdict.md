# Phase IX Final Verdict — MINK-PRAXIS (PRISM-2 -> PRAXIS-V2)

**Selected Phase IX Verdict:** **Verdict B — Refined `PRAXIS-V2` resolves critical Phase VIII failure modes (`distractor_heavy`, `long_copy T=512`), preserves strong token/FLOP/OOD efficiency advantages over `GQA+RoPE`, and passes all `44/44` automated checks — while leaving `41M/313M` macro scaling explicitly gated on AMD MI300X GPU execution.**

---

## 1. Executive Scorecard: Solved vs Partially Improved vs Unsolved

| Capability / Test Domain | `GQA+RoPE` Control | Phase VIII `PRAXIS-V1` | Phase IX `PRAXIS-V2` | Status |
|---|---:|---:|---:|---|
| `distractor_heavy_20_20` (3 seeds) | `0.0764` | `0.3455` (`0.0521` P8) | **`1.0000`** (`1.0, 1.0, 1.0`) | **SOLVED** (`+92.4%` vs GQA) |
| `distractor_32` (2 seeds) | `0.1302` | `0.2396` | **`1.0000`** (`1.0, 1.0`) | **SOLVED** |
| `distractor_64` (2 seeds) | `0.0912` | `0.5209` (`0.04 / 1.0`) | `0.5313` (`1.0 / 0.06`) | **Boundary** (LR/warmup sensitivity) |
| `assoc_base` / `collision_base` | `0.0886 / 0.3568` | `0.5287 / 1.0000` | **`1.0000 / 1.0000`** | **SOLVED** |
| `long_copy T=512` (`dist=256`) | `0.0154` | `0.0172` | **`0.9961`** | **SOLVED** (`+98.1%` vs GQA) |
| `variable_order` / `temporal_override` | `0.0243 / 1.0000` | `0.8715 / 1.0000` | **`0.8663 / 1.0000`** | **Preserved** (`1/3` seeds `0.599`) |
| `conditional` (2-hop value gate) | `0.0712` | `0.0504` | **`0.2969`** | **Improved `5.9×`**, still partial |
| `two_hop` / `three_hop` (4L cold) | `0.351 / 0.519` | `0.340 / 0.517` | `0.339 / 0.509` | **UNSOLVED at 4L** (chance ceiling) |
| `long_assoc >= 64` (IX-B, `batch=6..8`) | `0.02–0.04` | `0.02–0.04` | `0.02–0.07` | **Gated** (`1.00` without `out_gate`) |
| OOD Distractors (`16`) / Records (`6`) / Noise | `0.050 / 0.102 / 0.130` | — | **`0.984 / 1.000 / 0.992`** | **Strong Zero-Shot OOD** |
| OOD Distance Extrapolation (`8 -> 32`) | `0.0443` | — | `0.7214` (`0.469 / 0.974`) | **Partial** (seed variance) |
| MINK LM `180K` ID / Rust OOD (`307.2K` tok) | `3.2978 / 4.1677` | **`2.5789`** / `3.8054` | `2.6937` / **`3.7770`** | **`3×` fewer tokens/FLOPs vs GQA** |
| MINK LM `2.69M` ID / Rust OOD (`T=128`) | `3.9659 / 4.5820` | — | **`3.5585 / 4.1499`** | **`-0.41 / -0.43` nats vs GQA** |
| CPU Throughput Crossover (`T=2048 -> 4096`) | `3,717 -> 1,454 tok/s` | `3,708 -> 2,040 tok/s` | **`4,177 -> 2,074 tok/s`** | **`1.12× -> 1.43×` faster than GQA** |
| Automated Test Suite (`Phase VIII + IX`) | — | `28 / 28` | **`44 / 44`** (`0` skips) | **All Pass** |
| `41M` / `313M` × `15B–30B` Training | `meta`-verified | `meta`-verified | `meta`-verified | **`BLOCKED` locally** (requires MI300X) |

---

## 2. Key Scientific & Engineering Discoveries of Phase IX

1. **Macro-Block Ordering Dominated Normalization (`Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM`):** Adding per-head `o_norm` and `out_gate` while keeping `KRAM` at Layer 0 (`v2_kram0_onorm_gate`) still failed `distractor_heavy_20_20` (`0.3090`, residual amplification `2.45–5.66×`). Moving `Anchor-KV -> Anchor-SharedKV` to Layers 0–1 ahead of stabilized `KRAM` resolved `distractor_heavy_20_20` (`1.0000`), `distractor_32` (`1.0000`), and `long_copy T=512` (`0.9961`).
2. **No Module Is Redundant, But `out_gate` Carries a Real Tradeoff:** Ablations ([ablation_report.md](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/reports/ablation_report.md)) prove `LowRankKeyContext` (`no_key_ctx` fails everything), `QK-RMSNorm` (`no_qk_norm` drops to `3%` retrieval), KRAM `o_norm`, `KRAM`, and `Anchor-SharedKV` each carry essential load. Removing KRAM `out_gate` boosts sparse `long_assoc_64` to `1.0000 / 1.0000` while sacrificing `+0.082` nats on dense `mink_lm`.
3. **Where Compute Goes & Why Crossover Happens (`Phase IX-J/E`):** At short `T <= 1024`, un-fused PyTorch `chunk_kram` solves (`~15–17 ms/block` at `T=256`) make `PRAXIS-V2` slower than `SDPA GQA`, whereas `O(T)` KRAM overtakes `O(T^2)` GQA cleanly from **`T=2048` (`+12.4%`) to `T=4096` (`+42.6%`)**. For `48K`-vocab scaling at `d <= 256`, the LM head projection exceeds the entire 4-layer body (`389.5 ms` vs `352.5 ms` at `T=1024`).
4. **Honest `V1 -> V2` LM Lag:** Stabilizing KRAM (`res_scale=0.25` + `Anchor` first) adds `+0.11 to +0.14` nats to short-context in-domain LM loss vs `V1` while yielding the **lowest unseen Rust OOD loss** (`3.7770` at `307.2K` tokens) and **still beating `GQA+RoPE` by `-0.57` to `-0.77` nats (`~3×` fewer tokens/FLOPs)**.
5. **Corpus Repetition Cannot Replace `15B–30B` Token Diversity:** Training `PRAXIS-V2` on `53×` repeated tiny data collapses generalization (`2.80 -> 6.67` nats, though `4.48` nats more resilient than `GQA`'s `11.15`). Clean, deduplicated progressive-length curricula (`smooth_32_64_128`) work cleanly without destabilizing `PRAXIS-V2`.

---

## 3. Go / No-Go Path Toward `313M × 30B` Tokens on AMD Instinct MI300X

1. **Kernel Gate Before `30B` Spend:** Implement a fused Triton/HIP `chunk_kram` kernel and FlashAttention2/AOTriton dispatch inside `AnchorGQABlockV2`, and verify `praxis_amd_smoke_test.py --variant praxis_v2` passes BF16 forward/backward and throughput scaling on real `ROCm` hardware.
2. **41M Validation Pilot (`1B–3B` tokens, `T=4096`):** Benchmark `PRAXIS-V2` (`41,102,626`p) head-to-head against `GQA-41M` (`41,103,872`p), **explicitly testing `kram_residual_scale_init` (`0.25` vs `0.50` / `1.0` with warmup) and `use_kram_out_gate` (`True` vs `False`)** to capture `V1`'s dense-LM convergence edge while retaining `V2`'s distractor & long-context robustness.
3. **`313M × 30B` Target Run (and `40B` Optional Extension):** With `192 GB` HBM3 on MI300X (`5.02 GB` static BF16/FP32 optimizer state), execute progressive `T=2048 -> 4096 -> 8192` training (`0.0657–0.0748 ZFLOPs`, saving `11.8%–19.3%` analytical FLOPs and `4×` inference KV cache vs `GQA-313M`).

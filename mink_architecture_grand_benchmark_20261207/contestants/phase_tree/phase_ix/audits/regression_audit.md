# Phase IX Regression Audit (`Phase VIII -> Phase IX`)

**Objective:** Verify zero behavioral regressions against frozen Phase VIII tests, configs, and baseline claims while quantifying every positive and negative shift introduced by `PRAXIS-V2` across harder tasks.

---

## 1. Frozen Phase VIII Artifact & Code Integrity

- **`D:\code\mink`:** Git `HEAD = 08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc`; `git status --porcelain` = `119` lines (exact baseline untouched); `0` `__pycache__` directories inside `D:\code\mink`.
- **Frozen Phase VIII Files (`src/`, `configs/`, `tests/`, `benchmarks/`, `experiments/`, `audits/`, `reports/`):** Unmodified; all `28/28` Phase VIII tests continue passing (`final_phase9_pytest.log`).

---

## 2. Head-to-Head Capability Comparison: Phase VIII `PRAXIS-V1` vs Phase IX `PRAXIS-V2` vs `GQA+RoPE`

| Benchmark / Metric | `GQA+RoPE` Control | Phase VIII `PRAXIS-V1` | Phase IX `PRAXIS-V2` | Regression / Improvement Verdict |
|---|---:|---:|---:|---|
| **`distractor_heavy_20_20` (3 seeds)** | `0.0764` | `0.3455` (`0.0521` in P8 700-step) | **`1.0000`** (`1.0, 1.0, 1.0`) | **Massive Fix (`+0.6545` vs V1)** |
| `distractor_32` (2 seeds) | `0.1302` | `0.2396` | **`1.0000`** (`1.0, 1.0`) | **Solved (`100%`)** |
| `distractor_64` (2 seeds) | `0.0912` | `0.5209` (`0.04 / 1.0`) | `0.5313` (`1.0 / 0.06`) | **Boundary** (interleaved `0.5026`, high LR sensitivity) |
| `assoc_base` (`Phase IX-A`, 2 seeds) | `0.0886` | `0.5287` (`1.0 / 0.06`) | **`1.0000`** (`1.0, 1.0`) | **More reliable than V1** |
| `collision_base` (`Phase IX-A`, 2 seeds) | `0.3568` | **`1.0000`** | **`1.0000`** | **Preserved** |
| `long_copy T=512` (`dist=256`, 2 seeds) | `0.0154` | `0.0172` | **`0.9961`** | **Massive Fix (`+0.9789` vs V1)** |
| `long_assoc >= 64` (IX-B, `batch=6..8`) | `0.02–0.04` | `0.02–0.04` | `0.02–0.07` | **Shared Weakness** (fixed to `1.00` in IX-I via `no_kram_out_gate`) |
| `variable_order` (IX-C, 3 seeds) | `0.0243` | **`0.8715`** | **`0.8663`** (`1.0, 1.0, 0.60`) | **Preserved (`-0.005` noise)** |
| `temporal_override` (IX-C, 3 seeds) | `1.0000` | `1.0000` | `1.0000` | **Preserved** |
| `conditional` (IX-C, 3 seeds) | `0.0712` | `0.0504` | **`0.2969`** | **`5.9×` improvement**, still sub-optimal |
| `two_hop` / `three_hop` (4L cold) | `0.351 / 0.519` | `0.340 / 0.517` | `0.339 / 0.509` | **Unresolved Ceiling at 4L** (chance `~1/3`, `~1/2`) |
| MINK LM `tiny_180k` ID (`T=64`, 500 st) | `3.4833` | **`2.8004`** | `2.9088` | **Real Tradeoff:** `-0.575` vs GQA, **`+0.108` behind V1** |
| MINK LM `tiny_180k` Rust OOD (`500 st`) | `4.1684` | `3.8412` | **`3.8329`** | **Better OOD Rust than V1 & GQA** |
| MINK LM `small_500k` ID (`T=256`) | `3.5616` | **`2.6461`** | `2.7898` | **`-0.772` vs GQA, `+0.144` behind V1** |
| MINK LM `budget 307.2K` ID / Rust OOD | `3.2978 / 4.1677` | **`2.5789`** / `3.8054` | `2.6937` / **`3.7770`** | **`3×` token win vs GQA; V2 leads Rust OOD** |
| CPU Long-Context `T=2048 -> 4096` | `551 -> 2816 ms` | `552 -> 2008 ms` | **`490 -> 1975 ms`** | **Fastest at `T >= 2048` (`+42.6%` tok/s vs GQA @ 4096)** |
| Pytest Pass Count | `28 / 28` | `28 / 28` | **`44 / 44`** | **Zero Regressions** |

---

## 3. Regression Diagnosis Summary

`PRAXIS-V2` introduces **zero software or stability regressions** and achieves **two decisive qualitative breakthroughs** over Phase VIII (`distractor_heavy_20_20: 0.3455 -> 1.0000`, `long_copy T=512: 0.0172 -> 0.9961`), plus strongest unseen-Rust OOD LM loss (`3.7770`). Its one measurable cost is a **`+0.11 to +0.14` nats dense-LM validation lag relative to `PRAXIS-V1`** on short-context (`T=64..256`) runs (`2.9088` vs `2.8004` at `180K`), traced cleanly to `res_scale=0.25` damping KRAM contributions and placing `KRAM` in layers 2–3 rather than layer 0. Even with that lag, `PRAXIS-V2` still outperforms `GQA+RoPE` by **`-0.57` to `-0.77` nats** across all measured scales (`180K`, `627K`, `2.69M`, `4.64M`).

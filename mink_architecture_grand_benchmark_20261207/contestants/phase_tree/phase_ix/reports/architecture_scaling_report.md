# Phase IX-E: Architecture Parameter & Sequence Scaling Report

**Data Sources:**
- [`phase9d_lm_scaling.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9d_lm_scaling.csv) (`180K`, `627K`, `2.69M`)
- [`phase9e_5m_benchmark.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9e_5m_benchmark.csv) (`4.6M`)
- [`phase9e_long_context_rss.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9e_long_context_rss.csv) (`T=512..4096`)
- [`phase9r_macro_313m_analytical.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9r_macro_313m_analytical.csv) (`41M`, `313M` `meta`-verified configs)

---

## 1. Empirical Scaling Ladder (`180K -> 4.6M`) & Hardware Boundaries

| Scale Tier | Model (`GQA / V2`) | Params (`GQA / V2`) | `L / d / Hq / Hkv` | Empirical Status on i7-10700 (8 GB RAM) | Key Empirical Observation |
|---|---|---|---|---|---|
| Tiny Reasoning | `GQA / V2` | `37,152 / 37,712` | `4 / 32 / 4 / 1` | Executed (`>100` runs) | `V2` solves `distractor_heavy_20_20` (`1.00` vs `0.08`) and `T=512` copy (`0.996` vs `0.015`) |
| `tiny_180k` LM | `GQA / V2` | `172,608 / 176,952` | `4 / 64 / 4 / 1` | Executed (3 seeds × 500 steps) | `V2` beats `GQA` (`2.9088` vs `3.4833` ID; `3.8329` vs `4.1684` Rust OOD) |
| `small_500k` LM | `GQA / V2` | `623,744 / 627,272` | `4 / 128 / 4 / 1` | Executed (2 seeds, `T=128, 256`) | `V2` gains depth at `T=256` (`2.7898` vs `3.5616` ID; `-7.0%` FLOPs) |
| `med_1m` (`~2.7M`) | `GQA / V2` | `2,657,472 / 2,687,866` | `8 / 192 / 6 / 2` | Executed (`T=128`, 150 steps) | **`V2` retains `-0.407` ID and `-0.432` OOD advantage (`424.5 MB` RSS)** |
| `scale_5m` (`~4.6M`) | `GQA / V2` | `4,591,872 / 4,642,530` | `8 / 256 / 8 / 2` | Executed (`T=128`, 30 steps) | Early LM (`4.6283` V2 vs `8.4389` GQA Go loss, `2032.7 tok/s`, `472.6 MB` RSS) |
| **`41M_pilot`** | `GQA / V2` | `41,103,872 / 41,102,626` | `8 / 512 / 8 / 2` | **BLOCKED for multi-step training on 8 GB CPU** (`meta`-verified only) | Verified `-0.003%` param match; AdamW + activations exceed 8 GB CPU practical budget |
| **`313M_target`** | `GQA / V2` | `313,467,904 / 313,458,516` | `24 / 1024 / 16 / 4` | **BLOCKED on 8 GB CPU** (`meta`-verified only) | Requires AMD MI300X (analytical `-19.3%` FLOPs at `T=8192`, `4×` smaller KV cache) |

---

## 2. Long-Context Width/Length Scaling (`T=512 -> 4096`)

From `phase9e_long_context_rss.csv` (`d=64, 4L, B=1`):
- `GQA` latency grows superlinearly as `O(T^2)` begins dominating (`39.4 ms` at `512` -> `129.3 ms` at `1024` -> `551.0 ms` at `2048` -> **`2816.4 ms`** at `4096`, **`71.5×`** slowdown for `8×` length!).
- `PRAXIS-V2` grows more gently (`56.1 ms` at `512` -> `152.1 ms` at `1024` -> **`490.4 ms`** at `2048` -> **`1974.9 ms`** at `4096`, `35.2×` slowdown because 2 of 4 layers are linear `KRAM`), overtaking `GQA` at `T=2048` (`+12.4%` tok/s) and **`T=4096` (`+42.6%` tok/s)**.
- With `Anchor` layers switched from eager `einsum` to FlashAttention/SDPA on MI300X and `KRAM` fused into a Triton kernel, this crossover will shift downward well below `T=2048`.

---

## 3. Scaling Failure Modes & Open Extrapolation Risks

1. **Multi-Hop Depth Scaling:** In `phase9c_associative_reasoning.csv`, `4`-layer models (`PRAXIS-V1`, `PRAXIS-V2`, and `GQA`) all stalled near chance on cold `two_hop` (`33.9%`–`35.1%`) and `three_hop` (`50.9%`–`51.9%`), whereas variable-order/temporal tasks succeeded (`86.6%` / `100%`). Whether the `24`-layer `313M` macro stack (`6` stacked `[Anchor-KV, Anchor-SharedKV, KRAM, KRAM]` macro-blocks) naturally learns 2–3-hop composition via depth (`24` vs `4` layers) cannot be tested locally on 8 GB CPU.
2. **`41M -> 313M` Quality Transfer Unverified:** Demonstrating large LM gains from `180K` to `2.69M` and short `4.6M` runs **does not yet prove** identical gaps hold after tens of billions of tokens at `41M` and `313M`. That remains the explicit purpose of the first `41M` MI300X pilot gate.

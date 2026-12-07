# Phase X-B: Baseline Reproduction & Bug Verification Report

**Data Sources:**
- [`baseline_reproduction.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_x/experiments/results/baseline_reproduction.csv) (`45` matched 3-seed runs across `GQA`, `PRAXIS-V1`, and frozen `PRAXIS-V2`)
- [`bug_and_oracle_repro.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_x/experiments/results/bug_and_oracle_repro.json) (`64` oracle checks + reproducible code bug triggers)

---

## 1. Reproduced Structural Bugs (`bug_and_oracle_repro.json`)

1. **`ISSUE-05` (`L=8` Streaming Crash Verified):** Both `PRAXISModel` (`V1`) and `PRAXISV2Model` (`V2`) crashed with **`RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1`** when running chunked `forward_with_state` with unequal splits `[4, 8]` at `layers=8` (`41M` and `313M` depths).
2. **`ISSUE-07` (`backend="flash_attn"` Silently Ignored by Frozen V2):** Verified `PRAXISV2Model` runs forward without raising when `backend="flash_attn"` is configured on a CPU-only machine, silently executing quadratic `einsum` attention instead of failing closed.
3. **Oracle Integrity:** Independent causal solver `oracle_solve_kv` matched **`64 / 64`** batches across adversarial distractor, 1/2/3/4-hop, conditional, and de-shortcutted temporal-override benchmarks.

---

## 2. 3-Seed Control Comparison (`baseline_reproduction.csv`, `95%` Wilson Intervals)

| Benchmark (`eval_n / seed`) | `GQA+RoPE` Mean `[Min–Max]` | `PRAXIS-V1` Mean `[Min–Max]` | Frozen `PRAXIS-V2` Mean `[Min–Max]` |
|---|---|---|---|
| `distractor_64` (`192`, `1200 st`) | `0.0729` `[0.0469–0.0885]` | `0.2621` `[0.0312–0.6927]` | `0.9792` `[0.9375–1.0000]` *(seed 0 below 98% gate)* |
| `long_assoc_64` (`192`, `800 st, B=12`) | `0.0521` `[0.0469–0.0573]` | `0.0260` `[0.0208–0.0312]` | **`1.0000`** `[1.0000–1.0000]` *(but collapses at `B=8` / `dist >= 128`)* |
| `two_hop` (`192`, `1000 st`) | `0.2813` `[0.2500–0.3021]` | `0.3177` `[0.1771–0.3906]` | `0.3403` `[0.3229–0.3490]` *(exact `1/3` chance)* |
| `three_hop` (`192`, `1000 st`) | `0.4496` `[0.3906–0.5260]` | `0.4965` `[0.4740–0.5156]` | `0.4566` `[0.4219–0.5052]` *(exact `1/2` chance)* |
| `mink_lm_T64` ID Loss (`400 st, d=64`) | `3.3911` `[3.3480–3.4361]` | **`2.8464`** `[2.8074–2.8997]` | `2.9118` `[2.9102–2.9149]` (`+0.0654` lag vs V1) |
| `mink_lm_T64` Rust OOD (`400 st`) | `4.1872` | **`3.9059`** | `3.9136` |
| `mink_lm_T64` Mean CPU Time | **`9.72s`** | `16.77s` (`1.73×`) | `18.67s` (`1.92×` vs GQA) |

---

## 3. Confirmed Phase X Entry Baseline

Reproduced data confirms all core target gaps cleanly:
1. Frozen `V2` fails our stability target on `distractor_64` (`0.9375` on seed 0 here; `0.0625` in Phase IX `38,096`p) and uses inert filler rather than competing decoy records.
2. Cold `two_hop` and `three_hop` remain stuck at exact `1/chains` in-context random chance (`~34%`, `~46%`) across ALL 3 controls (`GQA`, `V1`, `V2`).
3. Short-context LM shows V2's reproducible `+0.0654` nats (`400` st) / `+0.1084` nats (`500` st) lag behind V1 and `~1.92×` short-sequence CPU slowdown vs GQA.

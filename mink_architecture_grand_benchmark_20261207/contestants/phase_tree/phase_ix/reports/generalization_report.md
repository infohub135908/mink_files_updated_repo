# Phase IX-M: Out-of-Distribution Generalization Report

**Data Sources:**
- [`phase9m_ood_generalization.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9m_ood_generalization.csv) (synthetic associative OOD suite, 2 seeds × 5 conditions × 16 eval batches)
- [`phase9d_lm_scaling.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9d_lm_scaling.csv) (zero-shot held-out Rust code language-modeling OOD across `180K`, `500K`, `2.7M`)

---

## 1. Associative Distribution Shift (`phase9m_ood_generalization.csv`)

Both `GQATransformer` (`37,152` params) and `PRAXIS-V2` (`37,712` params) were trained **strictly in-distribution** for `800` steps on `(records=4, distractors=4, query_dist=8)` (`lr=3e-3, V=64`) and evaluated **zero-shot (no fine-tuning)** across five regimes:

| Condition | Regime Shift vs Training | `GQA` (s0 / s1 / mean) | `PRAXIS-V2` (s0 / s1 / mean) | Delta |
|---|---|---:|---:|---:|
| `in_dist_4_4_8` | Baseline (`rec=4, dist=4, qd=8`) | `0.1198 / 0.0833` (`0.1016`) | `1.0000 / 1.0000` (**`1.0000`**) | **`+0.8984`** |
| `ood_distractors_16` | **4× unseen distractors** (`16` vs `4`) | `0.0417 / 0.0573` (`0.0495`) | `0.9688 / 1.0000` (**`0.9844`**) | **`+0.9349`** |
| **`ood_distance_32`** | **4× unseen query distance** (`32` vs `8`) | `0.0625 / 0.0260` (`0.0443`) | `0.4687 / 0.9740` (`0.7214`) | `+0.6771` *(seed variance)* |
| `ood_records_6` | **1.5× simultaneous key-value load** (`6` vs `4`) | `0.1042 / 0.0990` (`0.1016`) | `1.0000 / 1.0000` (**`1.0000`**) | **`+0.8984`** |
| `ood_noisy_prefix` | `2` corrupted noise tokens injected mid-gap | `0.1458 / 0.1146` (`0.1302`) | `0.9896 / 0.9948` (**`0.9922`**) | **`+0.8620`** |

**Honest Interpretation:**
- `PRAXIS-V2` generalizes **near-perfectly** to **4× more distractors (`98.4%`)**, **1.5× more concurrent pairs (`100%`)**, and **corrupted mid-gap prefix noise (`99.2%`)** without ever seeing them during training.
- **Distance Extrapolation Limitation (`ood_distance_32`):** Because training sequences never exceeded `query_dist=8` (never exercising RoPE phases or KRAM decay horizons past ~20 tokens), seed `0` dropped to **`46.87%`** at `dist=32` while seed `1` generalized to **`97.40%`**. Short-horizon training does not automatically lock in smooth long-distance RoPE extrapolation across every random seed.

---

## 2. Unseen Programming Language OOD Transfer (`phase9d_lm_scaling.csv`)

Models trained **exclusively** on Go, JavaScript, Python, and CLI docs (`249,859` tokens) and evaluated zero-shot on unseen Rust (`149,361` tokens across `map.rs` and `mod.rs`):

| Scale Tier | `seq_len` | Tokens | `GQA` Rust OOD Loss | `PRAXIS-V1` Rust OOD Loss | `PRAXIS-V2` Rust OOD Loss | Best Gain vs GQA |
|---|---:|---:|---:|---:|---:|---:|
| `tiny_180k` | `64` | `192,000` | `4.1684` | `3.8412` | **`3.8329`** | **`-0.3355` nats** |
| `small_500k` | `128` | `128,000` | `4.3438` | **`3.8741`** | `3.8854` | **`-0.4697` / `-0.4584` nats** |
| `small_500k` | `256` | `256,000` | `4.3819` | **`3.8469`** | `3.9121` | **`-0.5350` / `-0.4698` nats** |
| `med_1m` (`~2.7M`) | `128` | `38,400` | `4.5820` | — | **`4.1499`** | **`-0.4321` nats** |

Across all tested parameter scales and context lengths, PRAXIS architectures transfer shared syntactic/structural code representations to an unseen systems language (`Rust`) consistently better (`-0.34` to `-0.54` nats) than `GQA+RoPE`.

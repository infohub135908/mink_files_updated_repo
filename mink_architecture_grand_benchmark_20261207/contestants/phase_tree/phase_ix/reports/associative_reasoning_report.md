# Phase IX-C: Advanced Associative & Compositional Reasoning Report

**Data Source:** `phase_ix/experiments/results/phase9c_associative_reasoning.csv` (54 runs: 6 protocols × 3 models × 3 random seeds, `d_model=32`, 4 layers, disjoint randomized train/eval splits).

---

## 1. Three-Seed Quantitative Summary

| Protocol | Steps | GQA Mean (Seeds) | PRAXIS-V1 Mean (Seeds) | PRAXIS-V2 Mean (Seeds) | Structural Finding |
|---|---:|---|---|---|---|
| **`two_hop`** (`k1->k2->v`, 3 chains) | 1000 | `0.2639` (`0.3177, 0.2188, 0.2552`) | `0.3229` (`0.3594, 0.3437, 0.2656`) | `0.3403` (`0.3646, 0.3177, 0.3385`) | All 4L models plateau near value-pool chance (`1/3`) under 1-token terminal supervision |
| **`three_hop`** (`k1->k2->k3->v`, 2 chains) | 1200 | `0.4531` (`0.4792, 0.4115, 0.4687`) | `0.4757` (`0.4740, 0.4635, 0.4896`) | `0.4792` (`0.4635, 0.4896, 0.4844`) | All 4L models plateau near value-pool chance (`1/2`); 3 sequential hops exceed 2 Attention layers in PRAXIS |
| **`distractor_two_hop`** (4 chains, 16 fillers) | 1200 | `0.1684` (`0.1719, 0.1198, 0.2135`) | `0.1962` (`0.1615, 0.1771, 0.2500`) | `0.2327` (`0.2188, 0.2188, 0.2604`) | Same 4L multi-hop bottleneck (`~1/4`); `PRAXIS-V2` edges slightly ahead of `V1` and `GQA` |
| **`conditional`** (`COND_A/B`, same key) | 1000 | `0.0712` (`0.0833, 0.0521, 0.0781`) | `0.0504` (`0.0521, 0.0521, 0.0469`) | **`0.2969`** (`0.4271, 0.1510, 0.3125`) | **`PRAXIS-V2` beats `V1` by `5.9×` and `GQA` by `4.2×`**, but remains incomplete because `COND_X` lies at `t-2` relative to `val` |
| **`temporal_override`** (update + 12 fillers) | 900 | **`1.0000`** (`1.0, 1.0, 1.0`) | **`1.0000`** (`1.0, 1.0, 1.0`) | **`1.0000`** (`1.0, 1.0, 1.0`) | Parity at ceiling (`100%`) across all three architectures |
| **`variable_order`** (2-query exact seq match) | 1000 | `0.0243` (`0.0417, 0.0156, 0.0156`) | **`0.8715`** (`0.8698, 0.8594, 0.8854`) | **`0.8663`** (`1.0000, 1.0000, 0.5990`) | `PRAXIS-V1/V2` dominate `GQA` (`~36×` higher), though `V2` shows seed-2 variance (`0.5990`) |

---

## 2. Mechanistic Failure & Success Analysis

1. **Where PRAXIS-V2 & PRAXIS-V1 Excel (`variable_order`, `temporal_override`, relative edge on `conditional`):**
   - On `variable_order` (`[QUERY, k_a, k_b -> v_a, v_b]`), `LowRankKeyContext` collapses the 1-step key-to-value binding so both `PRAXIS-V1` (`0.8715`) and `PRAXIS-V2` (`0.8663`, hitting `1.0000` on 2/3 seeds) learn 2-slot multi-query recall rapidly while `GQA` stalls at `0.0243` because it must spend an entire attention layer building induction shifts.
   - On `conditional`, `PRAXIS-V1` collapses to `0.0504` because `KRAM_0` smears representations ahead of `Anchor_1`; moving `Anchor(KV)` to layer 0 (`PRAXIS-V2`) raises accuracy to `0.2969` (`up to 0.4271`). However, `PRAXIS-V2` still leaves ~70% error on 1-token `conditional` because the conditioning token `COND_A/COND_B` is `2` positions before `val` (`[COND_X, key, val]`), outside 1-step `LowRankKeyContext(u_{t-1})` reach without an extra hop.

2. **Honest Multi-Hop Ceiling Under Cold 1-Token Supervision (`two_hop`, `three_hop`, `distractor_two_hop`):**
   - **Zero sugar-coating:** All three 4-layer tiny (`d=32`) architectures failed to solve shuffled 2-hop and 3-hop chains under terminal-only (`1` token per ~30-token sequence) cross-entropy, instead converging to uniform guessing over the target namespace subset present in context (`~1/3` for 3 chains, `~1/2` for 2 chains, `~0.17–0.23` for 4 chains).
   - **Circuit-Depth Reason:** In a 4-layer `PRAXIS` stack (`2` Anchor attention layers + `2` KRAM layers), **3-hop shuffled graph traversal (`k1 -> k2 -> k3 -> v`) requires 3 sequential associative hops**, which structurally exceeds 2 attention layers if `KRAM` does not resolve a hop under cold terminal supervision. Even `2-hop` (`2` Anchor layers) suffers severe credit-assignment vanishing through shuffled pairs in `1,000` tiny steps without intermediate hop supervision or deeper stacks (`8`–`24` layers).

3. **Architectural Takeaway:**
   - Moving `Anchor(KV)` first (`PRAXIS-V2`) preserves variable-order recall (`2/3` seeds `1.0000`, mean `0.8663` vs `0.0243` GQA), preserves `temporal_override` (`1.0000`), and gives a `5.9×` improvement over `V1` on `conditional`, while exposing two genuine limitations: **1-step `KeyCtx` horizon (`t-1` vs `t-2`)** and **4-layer cold 1-token multi-hop credit assignment**.

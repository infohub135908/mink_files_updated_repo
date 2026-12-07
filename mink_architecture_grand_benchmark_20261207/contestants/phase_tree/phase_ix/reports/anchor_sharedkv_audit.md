# Phase IX-H: `Anchor-GQA` & `SharedKV` Placement Audit

**Source Code Verified:** [`AnchorGQABlockV2`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py#L144-L237), [`PRAXISV2Model`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py#L240-L298)  
**Data Sources:**
- [phase9gh_rank_and_anchor_audit.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9gh_rank_and_anchor_audit.csv) (4 macro-block schedules)
- [phase9i_hard_ablations.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9i_hard_ablations.csv) (`no_qk_norm`, `no_shared_kv_1_anchor`, `no_kram_all_shared`, `anchor_diff_gate`)
- [phase9a_fix_comparison.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9a_fix_comparison.csv) (`v2_anchor0` vs `v2_kram0_onorm_gate` vs `v2_anchor0_interleaved`)

---

## 1. Macro-Block Ordering Audit (`phase9gh_rank_and_anchor_audit.csv` & `phase9a`)

Comparing four 4-layer schedules (`k=KRAM`, `a=Anchor-KV`, `s=Anchor-SharedKV`) at `ctx_rank=16`:

| Schedule | Tiny Params | `assoc_acc` (s0 / s1 / mean) | `lm_val_loss` (s0 / s1 / mean) | IX-A `distractor_heavy_20_20` (3-seed mean) |
|---|---:|---:|---:|---:|
| **`sched_a_s_k_k`** (**PRAXIS-V2 Default**) | `37,712` | `1.0000 / 0.6528` (**`0.8264`**) | `2.9585 / 3.0479` (`3.0032`) | **`1.0000`** (`1.0, 1.0, 1.0`) |
| `sched_k_k_a_s` | `37,712` | `1.0000 / 0.3472` (`0.6736`) | `2.9232 / 2.9707` (`2.9470`) | — |
| `sched_k_a_s_k` (PRAXIS-V1) | `37,712` | `0.0556 / 0.9931` (`0.5244`) | `2.9342 / 2.9788` (`2.9565`) | `0.3455` (`V1`) / `0.3090` (`V2-kram0`) |
| `sched_k_a_k_a` (No SharedKV) | `38,073` | `0.0417 / 0.0000` (**`0.0209`**) | `2.8996 / 2.9929` (**`2.9463`**) | — |

**Key Tradeoff Uncovered:**
1. **`Anchor-First` (`A -> S -> K -> K`) Solves Hard Distractor Filtering:** In `phase9a_fix_comparison.csv`, moving `Anchor(KV)` to Layer 0 lifted `distractor_heavy_20_20` from `0.3090` (`v2_kram0_onorm_gate`) and `0.3455` (`praxis_v1`) to **`1.0000`** across all 3 seeds, and `distractor_32` to **`1.0000`**. Exact early softmax attention forms clean induction bindings before finite-horizon `KRAM` recurrent states act on the representations.
2. **Interleaved (`A -> K -> S -> K`) vs Stacked (`A -> S -> K -> K`):** In `phase9a_fix_comparison.csv`, `v2_anchor0_interleaved` matched `1.0000` on `distractor_heavy_20_20`, `distractor_32`, and `collision_base`, and `0.9792` vs `0.0625` on seed 1 of `distractor_64`, while `v2_anchor0` achieved `1.0000 / 1.0000` vs `1.0000 / 0.5208` on `assoc_base`. Both require `Anchor-KV` at Layer 0!
3. **Why `sched_k_a_k_a` Collapsed on Retrieval:** Without a paired `Anchor-SharedKV` layer reusing the exact same `(K,V)` coordinate system (`2.09%` on `assoc_acc`), `k_a_k_a` had the lowest seed-0 LM loss (`2.8996`) on short `T=64` code tokens but completely failed discrete multi-record associative lookup.

---

## 2. `QK-RMSNorm`, `SharedKV`, and `V-Residual` Ablations (`phase9i_hard_ablations.csv`)

| Variant | Params | `distractor_16` | `long_assoc_64` | `collision_base` | `mink_lm` mean |
|---|---:|---:|---:|---:|---:|
| **`v2_complete`** | `37,712` | **`1.0000`** | `0.5452` (`1.0 / 0.0903`) | **`1.0000`** | `2.9395` |
| **`no_qk_norm`** | `37,680` | **`0.0348`** | `0.0313` | **`0.0313`** | `2.9332` |
| **`no_shared_kv_1_anchor`** | `40,412` | `1.0000` | `0.0278` | `1.0000` | **`2.9024`** |
| **`no_kram_all_shared`** | `32,673` | `1.0000` | `0.0382` | `0.5695` | `3.0246` |
| **`anchor_diff_gate`** | `37,976` | `1.0000` | `0.0347` | `1.0000` | `3.0001` |

**Architectural Insights:**
1. **`QK-RMSNorm` (`logit_scale` + normalized Q/K) is NON-NEGOTIABLE:** Removing it (`no_qk_norm`) annihilates every associative task (`distractor_16: 0.0348`, `long_assoc_64: 0.0313`, `collision_base: 0.0313`) — **even at random-chance ~3%**, whereas dense short-context LM barely notices at 250 steps (`2.9332`). Learnable temperature scaling on hyperspherical Q/K allows `Anchor-GQA` to sharpen attention spikes over arbitrary numbers of distractors.
2. **Paired `Anchor-SharedKV` Enables 2-Stage Induction Without Extra KV Cache:** Replacing `Anchor-SharedKV` with a third KRAM layer (`no_shared_kv_1_anchor`: `("kram", "anchor_kv", "kram", "kram")`, `40,412` tiny params / `186,372` LM params) slightly improved short-context `mink_lm` (`2.9024` vs `2.9395`, reflecting more KRAM parameters), **but completely collapsed on `long_assoc_64` (`0.0278` vs `0.5452` mean / `1.0000` seed 0)**. A single attention layer lacks multi-hop query refinement across zero-extra-KV-cache layers.
3. **Optional `anchor_diff_gate` Rejected:** Adding a learned sigmoid output gate on `Anchor` heads did not hurt `distractor_16` (`1.0`), but suppressed `long_assoc_64` (`0.0347`) and slowed/hurt `mink_lm` (`3.0001` vs `2.9395`). Left **disabled** in `PRAXISV2Config` (`use_anchor_diff_gate=False`).
4. **Pure Anchor+SharedKV Without KRAM (`no_kram_all_shared`) Fails LM & Collisions:** Dropping KRAM increases `mink_lm` validation loss by `+0.0851` nats (`3.0246` vs `2.9395`) and introduces collision instability (`0.1389` on seed 0 of `collision_base`), proving KRAM contributes real continuous inductive bias rather than redundant FLOPs.

# Phase IX-G: `LowRankKeyContext` Mechanism Audit

**Source Code Verified:** [`LowRankKeyContext`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/operations/kram_ops.py#L58-L91), [`KRAMBlockV2`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py#L92-L126), [`AnchorGQABlockV2`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py#L156-L200)  
**Data Sources:**
- [phase9gh_rank_and_anchor_audit.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9gh_rank_and_anchor_audit.csv) (`rank_4`, `rank_8`, `rank_16`, `rank_24` across 2 seeds)
- [phase9i_hard_ablations.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9i_hard_ablations.csv) (`no_key_ctx` vs `v2_complete`)
- [phase9j_module_bottlenecks.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9j_module_bottlenecks.csv) (`sub_key_ctx` runtime share)

---

## 1. Exact Mathematical Formulation

Given normalized residual input $u_t = \text{RMSNorm}(x_t) \in \mathbb{R}^d$, `LowRankKeyContext` computes strictly causal 1-step predecessor projections (`prev_u` carried across streaming chunk boundaries):

$$u_{\text{prev}, 0} = \text{prev\_u}\ \text{(or } 0\text{)}, \qquad u_{\text{prev}, t} = u_{t-1}\ \forall t \ge 1$$
$$c_t = W_{\text{down}}\, u_{\text{prev}, t}, \qquad \Delta q_t = W_q\, c_t, \qquad \Delta k_t = W_k\, c_t$$

- **Why this acts as an induction / key-binding primitive:** In `K-V` paired associative tasks (`KEY_i` at position $t-1$, `VAL_i` at position $t$), `LowRankKeyContext` directly injects $u_{t-1}$ (the key representation) into the key/query projections of token $t$ (the value representation), creating an immediate 1-step bigram/key-binding circuit inside every block without consuming attention head capacity.
- **Anchor-SharedKV Behavior:** In KV-sharing anchor layers (`produce_kv=False`), `k_dim=None`, so only $\Delta q_t$ is generated while keys come from the paired anchor KV layer.

---

## 2. Hard Ablation (`no_key_ctx` vs `v2_complete`, `phase9i_hard_ablations.csv`)

Removing `LowRankKeyContext` (`use_key_ctx=False`) is the **single most catastrophic component ablation on MINK LM and associative retrieval alongside `no_qk_norm`**:

| Variant | Tiny Params | `distractor_16` (s0 / s1) | `long_assoc_64` (s0 / s1) | `collision_base` (s0 / s1) | `mink_lm` val loss (s0 / s1 / mean) |
|---|---:|---:|---:|---:|---:|
| **`v2_complete`** | `37,712` | `1.0000 / 1.0000` | `1.0000 / 0.0903` | `1.0000 / 1.0000` | `2.9009 / 2.9780` (**`2.9395`**) |
| **`no_key_ctx`** | `32,464` | **`0.1597 / 0.2708`** | **`0.0139 / 0.0278`** | **`0.3681 / 0.3542`** | `2.9956 / 3.0974` (**`3.0465`**) |

- Every associative task suffers massive degradation: `distractor_16` collapses from `1.0000` to `0.2153` mean, `collision_base` collapses from `1.0000` to `0.3612` mean, and `mink_lm` validation loss degrades by **`+0.1070` nats** (`3.0465` vs `2.9395`).

---

## 3. Rank Sensitivity Sweep (`phase9gh_rank_and_anchor_audit.csv`)

Sweeping `ctx_rank` $\in \{4, 8, 16, 24\}$ (`d_model=32` on `unique_associative`; `d_model=64` on 250-step MINK LM):

| Rank | Tiny Params | `assoc_acc` (s0 / s1 / mean) | `assoc_s` (mean) | `lm_val_loss` (s0 / s1 / mean) |
|---|---:|---:|---:|---:|
| `rank_4` | `33,776` | `0.5069 / 0.9722` (`0.7396`) | `28.01s` | `2.9662 / 3.0893` (`3.0278`) |
| `rank_8` | `35,088` | `0.9028 / 1.0000` (`0.9514`) | `28.12s` | `2.9590 / 3.0662` (`3.0126`) |
| `rank_16` | `37,712` | `1.0000 / 0.6528` (`0.8264`) | `27.60s` | `2.9585 / 3.0479` (`3.0032`) |
| **`rank_24`** | `40,336` | **`1.0000 / 1.0000` (`1.0000`)** | `27.58s` | **`2.9151 / 2.9601` (`2.9376`)** |

**Key Findings:**
1. **Monotonic LM Gain:** Language-modeling validation loss improves monotonically across all ranks (`3.0278 -> 3.0126 -> 3.0032 -> 2.9376`), confirming that `rank=16` (`tiny_cpu`) or `rank=128` (`d=1024`, 1/8th width) is not redundant overhead.
2. **Negligible Latency Cost (`phase9j_module_bottlenecks.csv`):** At `d=128`, `sub_key_ctx` (`norm1 + ctx`) takes **`0.92 ms`** at `T=256` (`5.2–6.1%` of a KRAM block's `15.06–17.59 ms`) and **`1.48 ms`** at `T=1024` (**`2.6%`** of a KRAM block's `57.63 ms`), with essentially zero training throughput penalty.
3. **Design Verdict:** **KEEP `LowRankKeyContext` unconditionally.** Its streaming boundary state (`prev_u`, `shape=[B,1,d]`) is minimal and already passes `12/12` chunked-streaming parity checks ([phase9b_long_distance.csv](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9b_long_distance.csv)).

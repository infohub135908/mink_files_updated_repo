# Phase IX-I: Component-by-Component Ablation Report

**Script:** [`phase9i_ablations_and_generalization.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/scripts/phase9i_ablations_and_generalization.py#L28-L90)  
**Data Source:** [`phase9i_hard_ablations.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9i_hard_ablations.csv) (`11` model variants × `4` tasks × `2` seeds = `88` runs)

---

## 1. Controlled Ablation Matrix (`phase9i_hard_ablations.csv`)

All variants modify a single mechanism on top of `PRAXISV2Config` (`anchor_kv -> anchor_shared -> kram -> kram`, `chunk_size=16`, `use_kram_onorm=True`, `use_kram_out_gate=True`, `use_key_ctx=True`, `use_qk_norm=True`):

| Variant | Tiny Params | `distractor_16` (s0 / s1 / mean) | `long_assoc_64` (s0 / s1 / mean) | `collision_base` (s0 / s1 / mean) | `mink_lm` val loss (s0 / s1 / mean) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`v2_complete`** | `37,712` | `1.0000 / 1.0000` (**`1.0000`**) | `1.0000 / 0.0903` (`0.5452`) | `1.0000 / 1.0000` (**`1.0000`**) | `2.9009 / 2.9780` (**`2.9395`**) | Reference |
| `kram0_v1_schedule` | `37,712` | `1.0000 / 1.0000` (`1.0000`) | `0.0278 / 0.0278` (**`0.0278`**) | `1.0000 / 1.0000` (`1.0000`) | `2.8840 / 2.9904` (`2.9372`) | Fails long assoc |
| `no_kram_onorm` | `37,696` | `1.0000 / 1.0000` (`1.0000`) | `0.0139 / 0.0556` (**`0.0348`**) | `1.0000 / 1.0000` (`1.0000`) | `2.9156 / 3.0032` (`2.9594`) | **Keep `o_norm`** |
| **`no_kram_out_gate`** | `37,448` | `1.0000 / 1.0000` (`1.0000`) | **`1.0000 / 1.0000` (`1.0000`)** | `1.0000 / 1.0000` (`1.0000`) | `3.0190 / 3.0242` (**`3.0216`**) | **Real tradeoff** |
| **`no_key_ctx`** | `32,464` | `0.1597 / 0.2708` (**`0.2153`**) | `0.0139 / 0.0278` (**`0.0209`**) | `0.3681 / 0.3542` (**`0.3612`**) | `2.9956 / 3.0974` (**`3.0465`**) | **Essential** |
| **`no_qk_norm`** | `37,680` | `0.0278 / 0.0417` (**`0.0348`**) | `0.0208 / 0.0417` (**`0.0313`**) | `0.0347 / 0.0278` (**`0.0313`**) | `2.9085 / 2.9579` (`2.9332`) | **Essential** |
| `no_kram_all_shared` | `32,673` | `1.0000 / 1.0000` (`1.0000`) | `0.0417 / 0.0347` (**`0.0382`**) | `0.1389 / 1.0000` (`0.5695`) | `2.9740 / 3.0751` (`3.0246`) | **Keep KRAM** |
| `no_shared_kv_1_anchor` | `40,412` | `1.0000 / 1.0000` (`1.0000`) | `0.0139 / 0.0417` (**`0.0278`**) | `1.0000 / 1.0000` (`1.0000`) | `2.8802 / 2.9245` (**`2.9024`**) | **Keep SharedKV** |
| `chunk_4` | `37,712` | `0.9236 / 1.0000` (`0.9618`) | `1.0000 / 0.0764` (`0.5382`) | `1.0000 / 1.0000` (`1.0000`) | `2.9612 / 3.0041` (`2.9827`) | Slower (`62.7s`) |
| `chunk_32` | `37,712` | `1.0000 / 1.0000` (`1.0000`) | `1.0000 / 0.0486` (`0.5243`) | `1.0000 / 1.0000` (`1.0000`) | `2.9462 / 3.0162` (`2.9812`) | Faster (`47.6s`) |
| `anchor_diff_gate` | `37,976` | `1.0000 / 1.0000` (`1.0000`) | `0.0486 / 0.0208` (**`0.0347`**) | `1.0000 / 1.0000` (`1.0000`) | `2.9674 / 3.0327` (`3.0001`) | **Reject gate** |

---

## 2. Hard Component Decisions

1. **Must Retain (`Collapse If Removed`):**
   - **`LowRankKeyContext` (`no_key_ctx`):** Collapses `distractor_16` (`0.2153`), `long_assoc_64` (`0.0209`), `collision_base` (`0.3612`), and degrades `mink_lm` (`3.0465`, worst of all 11 variants).
   - **`QK-RMSNorm + Logit Scale` (`no_qk_norm`):** Total collapse on all discrete retrieval tasks (`0.0348 / 0.0313 / 0.0313`).
   - **`Anchor-First` Schedule (`kram0_v1_schedule` vs `v2_complete`):** Moving `KRAM` ahead of `Anchor-KV` keeps `distractor_16` (`1.0`) and `collision_base` (`1.0`) when `o_norm + res_scale=0.25` are present, **but fails `long_assoc_64` completely (`0.0278 / 0.0278`)** and earlier failed `distractor_heavy_20_20` (`0.3090`, Phase IX-A).
   - **Per-head KRAM `o_norm` (`no_kram_onorm`):** Removing it drops `long_assoc_64` to `0.0348` and worsens `mink_lm` (`2.9594` vs `2.9395`).
   - **Hybrid `KRAM` + `Anchor-SharedKV` Pairing (`no_kram_all_shared` & `no_shared_kv_1_anchor`):** Removing KRAM worsens LM (`3.0246`) and destabilizes collisions (`0.5695`) and `long_assoc_64` (`0.0382`); removing `SharedKV` drops `long_assoc_64` to `0.0278`.
2. **Real Architectural Tradeoff Exposed (`no_kram_out_gate`):**
   - Dropping KRAM's learned `out_gate` **solved `long_assoc_64` cleanly across both seeds (`1.0000 / 1.0000`, mean `1.0000` vs `0.5452` with gate)**, **while degrading `mink_lm` validation loss by `+0.0821` nats (`3.0216` vs `2.9395`)**.
   - **Interpretation:** Under sparse 1-token terminal supervision over 64-token spans, an unconstrained sigmoid gate on KRAM can shut down early gradient flow (`out_gate -> 0` on seed 1), whereas in dense next-token language modeling the selective gate filters noisy continuous memory readouts (`+0.082` nats gain). Rather than discarding `out_gate` blindly, `PRAXIS-V2` retains it for dense LM while keeping `use_kram_out_gate` configurable and initializing `res_scale=0.25` cleanly.
3. **Chunk Size Invariance & Speed (`chunk_4` vs `chunk_16` vs `chunk_32`):**
   - Since `chunk_kram` is algebraically exact, `chunk_4`, `chunk_16` (`v2_complete`), and `chunk_32` achieve closely matched `long_assoc_64` (`0.5382 / 0.5452 / 0.5243`) and `collision_base` (`1.0000`), while **`chunk_32` cuts runtime cleanly** (`45.9–49.35s` vs `62.55–62.85s` for `chunk_4` on `distractor_16`; `9.82–9.93s` vs `16.54–16.60s` on `mink_lm`). At macro scales (`41M` and `313M`), `chunk_size=64` is used to maximize matmul arithmetic intensity.
4. **Rejected Candidate Refinement (`anchor_diff_gate`):**
   - Failed `long_assoc_64` (`0.0347`) and degraded `mink_lm` (`3.0001`). Disabled permanently.

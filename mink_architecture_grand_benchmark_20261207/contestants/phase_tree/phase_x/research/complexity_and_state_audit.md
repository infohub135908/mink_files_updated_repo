# Phase X-A: Complexity, Memory & State Audit

**Honest Asymptotic Complexity Classification:**  
Because `PRAXIS-V1` and `PRAXIS-V2` contain exact softmax `Anchor-GQA` layers (`L/2` layers of the `L`-layer stack: `L/4` KV-producing + `L/4` KV-sharing), **the full PRAXIS network is asymptotically $O(T^2 d)$ in compute**, NOT $O(T)$ linear! Its true advantage is a **`2.0×` reduction in quadratic attention compute** (`50%` KRAM linear layers) and a **`4.0×` reduction in KV-cache memory** (`25%` KV-producing layers) while retaining exact content lookup.

---

## 1. Per-Module Time, Activation & State Complexity (`B=1`, `L=4m`, `C` = chunk size)

| Component | Compute Complexity (`Fwd + Bwd`) | Decoding Persistent State (per sequence) | Activation Memory (`Training`) |
|---|---|---|---|
| `GQA+RoPE` (`L` layers) | $O\big(L(T d^2 + T d d_{\text{ffn}} + T^2 d)\big)$ | $2 L h_{kv} d_h T$ | $O\big(L(T d + T d_{\text{ffn}} + h_q T^2)\big)$ (eager) / $O(L T d)$ (Flash) |
| **`KRAMBlockV2` (`L/2` layers)** | $O\big(\frac{L}{2}(T d^2 + T d r + T d d_{\text{ffn}} + T C d + T C d_h h_q + \frac{T}{C} C^2 h_q + T h_q d_h^2)\big)$ -> **Strictly $O(T)$ in $T$** | **Constant:** $H_q d_h^2$ (`matrix_state`) $+ d$ (`prev_u`) | $O(T d + T d_{\text{ffn}} + T C h_q + \frac{T}{C} H_q d_h^2)$ |
| **`Anchor-KV` (`L/4` layers)** | $O\big(\frac{L}{4}(T d^2 + T d r + T d d_{\text{ffn}} + T^2 d)\big)$ -> **$O(T^2)$** | $2 h_{kv} d_h T$ (`kv_cache`) $+ d$ (`prev_u`) | Eager (`V2` bug `ISSUE-07`): $O(h_q T^2)$; Flash: $O(T d)$ |
| **`Anchor-SharedKV` (`L/4` layers)** | $O\big(\frac{L}{4}(T d^2 + T d r + T d d_{\text{ffn}} + T^2 d)\big)$ -> **$O(T^2)$** | **Constant:** $d$ (`prev_u`), reuses `Anchor-KV` cache! | Eager (`V2`): $O(h_q T^2)$; Flash: $O(T d)$ |
| **Tied LM Head + CE (`V=48K`)** | $O(B T d V)$ (`~94 ms` @ `T=256`, `390 ms` @ `T=1024` for `d=128`!) | `0` (tied to `embedding.weight`) | Eager `[B, T, V]` (**`1.6 GB` for `B=8,T=1024,V=48K`**); `chunked CE` cuts logits to `[B*T, 4096]` |

---

## 2. Exact Verified State Footprint (`313M`, BF16, `B=1`) vs `GQA-313M`

Parameters (`313,458,516` `PRAXIS-V2` vs `313,467,904` `GQA`, `-0.003%`), `d=1024, L=24, Hq=16, Hkv=4, dh=64`:
- **`GQA-313M` KV Cache:** `24 * 2 * 4 * 64 * 2 B` = **`24,576 B/token`** (`192.0 MiB` at `T=8192`, `384.0 MiB` at `T=16,384`).
- **`PRAXIS-V2-313M` KV Cache:** Only `6` `Anchor-KV` layers store KV = `6 * 2 * 4 * 64 * 2 B` = **`6,144 B/token`** (`48.0 MiB` at `T=8192`, `96.0 MiB` at `T=16,384` -> **`4.0×` / `75%` KV savings**).
- **`PRAXIS-V2-313M` Constant Recurrent State:**
  - `12` KRAM `matrix_state` (`16 × 64 × 64`): `3.00 MiB` (FP32) / `1.50 MiB` (BF16).
  - `24` `LowRankKeyContext` `prev_u` (`1024`): `48 KiB` (BF16).
  - Total constant state = **`~1.55–3.05 MiB`**, independent of `T`.

---

## 3. Why Short-Context (`T <= 512`) Has Overhead vs GQA on CPU/PyTorch

1. **Kernel-Launch & Solve Overhead:** In `chunk_kram`, solving two `C×C` unitriangular linear systems per chunk (`torch.linalg.solve_triangular`) plus a Python `for n in range(n_chunks):` loop incurs fixed overhead per chunk that dwarfs `O(T^2 d)` when $T \le 512, d \le 256$.
2. **Eager Quadratic Materialization in Frozen `V2`:** `AnchorGQABlockV2` removed V1's `"sdpa"` and `"flash_attn"` paths (`ISSUE-07`), forcing slow explicit `einsum` + masks (`101 ms` vs `GQA SDPA 71.5 ms` at `T=1024, d=128`). Restoring SDPA/FlashAttention inside `Anchor` plus vectorizing or fusing KRAM chunks is strictly necessary for both short-`T` parity and real AMD MI300X scaling.

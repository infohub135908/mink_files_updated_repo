# Frozen V2 equations and V3 deltas

For head `h`, V2 normalizes the pre-block residual `u_t = RMSNorm(x_t)`, forms normalized `q_t, k_t`, and updates fast memory

`S_t = alpha_t S_(t-1) + beta_t k_t (v_t - (alpha_t S_(t-1))^T k_t)^T`.

`alpha_t = sigmoid(W_alpha u_t + b_alpha)` and `beta_t = sigmoid(W_beta u_t + b_beta)`. The KRAM read is `r_t = q_t^T S_t`; V2 applies head RMSNorm and `sigmoid(W_g u_t)` before projection and bounded residual scale.

V2 Anchor attention stores RoPE-transformed Layer-0 `K,V`, and shared Anchor layers read that same stored cache. Its cache is causal, but the V2 `PRAXISState.v_anchor0` incorrectly persisted an *intra-chunk* value-residual tensor across calls.

V3 changes only:

`g_t = sigmoid(W_g u_t + gamma_h log(1 + RMS(r_t)))`

and uses `g_t RMSNorm(r_t)`. `gamma_h` starts at 1.0. This preserves a bounded output but makes the gate condition on read evidence. V3 reconstructs an incoming state with `v_anchor0=None`; only KV, KRAM matrix, previous normalized token, and position offset survive chunk boundaries.

The chunkwise WY implementation remains frozen V2 logic. Its sequential parity was already covered by the frozen suite; V3 does not alter it.

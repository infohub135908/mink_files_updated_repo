# Complexity and state audit

KRAM state is `B*H*d_h*d_h`; its chunk method has within-chunk `O(B*H*T*C*d_h)` interactions plus triangular solves and a Python loop over chunks. Anchor paths materialize `B*H*T*T` scores in the V2 math backend, so the complete model remains quadratic in sequence length and is not an end-to-end linear architecture.

V3 adds one RMS reduction, `log1p`, and one fused-shape gate addition per KRAM output: `O(B*T*H*d_h)` time and no persistent state. It removes no attention allocation and does not establish a throughput improvement.

Persistent streaming state must contain only causal history: KRAM matrix and predecessor `u`, Anchor KV cache, and position. `v_anchor0` has sequence-local shape `[B,T,Hkv,d_h]` and is not valid persistent state because the next call may have a different `T` and its Layer-0 value must be recomputed.

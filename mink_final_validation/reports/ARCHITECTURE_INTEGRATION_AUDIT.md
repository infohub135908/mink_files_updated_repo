# Architecture integration audit

## Verified control behavior

- GQA grouping: 16 query / 4 KV heads at target scale, and 8 / 2 at pilot scale.
- RoPE requires an even head dimension and is applied to Q/K before causal attention.
- `backend="flash_attn"` fails closed if `flash_attn` is unavailable; CPU `math` and optional SDPA paths are explicitly correctness backends, never labelled FlashAttention.
- Input-rank, dtype, context-length, and token-range contracts are enforced.

## Integration design, not implementation

The future hybrid adapter must call only pinned `fla.layers.KimiDeltaAttention` or `fla.layers.GatedDeltaNet`, preserve their returned cache, expose state reset and chunk boundaries, and place the result in an explicitly specified residual/norm/FFN wrapper. It must calculate its parameter count from instantiated modules, then match the GQA control within 1%.

No such adapter exists in this workspace. This is deliberate: adding an approximation would violate the fail-closed requirement. GPU kernel selection, BF16 behavior, cache parity, and training throughput remain GPU-only.

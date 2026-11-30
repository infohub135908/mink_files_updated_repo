# AMD smoke test

`src/amd_smoke_test.py` is designed for the isolated AMD Linux environment only. It refuses to run without a HIP device, rejects a non-MI300X/gfx942 target, refuses a missing `flash_attn` import, and never substitutes eager attention or SDPA after FlashAttention was requested.

It records GPU name/architecture, ROCm and PyTorch versions, FlashAttention version, BF16 tensor execution, explicit FlashAttention GQA causal forward, backward Q/K/V gradients, finite checks, exhaustive prefix-versus-future perturbation, peak allocated GPU memory, and synchronized tokens/s. It declares its backend as `flash_attn_func (required; no fallback)` only after that function actually runs.

Run:

```bash
python src/amd_smoke_test.py --length 2048 --batch 1 --heads 16 --kv-heads 4 --head-dim 64
python src/amd_smoke_test.py --length 4096 --batch 1 --heads 16 --kv-heads 4 --head-dim 64
```

No AMD GPU is available in the current environment. The script has **not** passed on MI300X; all AMD result fields are unmeasured. A failed run is a deployment blocker, not a reason to silently change backends.

The script was executed locally only to verify fail-closed behavior. It exited with `SMOKE TEST FAILED: no HIP/CUDA device visible`, as required; this is not an AMD smoke-test pass.

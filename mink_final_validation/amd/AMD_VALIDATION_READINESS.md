# AMD validation readiness

## Status: PARTIALLY READY — host access and integrations remain blocked

This package is prepared to fail closed. It is not evidence that any AMD test has run.

## Pinned research inputs

- Official FLA: `https://github.com/fla-org/flash-linear-attention`, commit `b967a5b1fd0f3b306f902e8b0ddf83f026293c7b`.
- Official FLA package metadata: Python >=3.10, ROCm extra with `torch>=2.7.0`.
- AMD Primus KDA guide inspected 2026-11-29: documents ROCm >=7.0 and `rocm/primus:v26.2` for its 8× MI300X pure-KDA guide.
- Exact future installation still requires reconciliation with the approved host's driver/container and PyTorch ROCm build; this avoids falsely pinning an unverified binary combination.

## Scripts

- `amd_smoke_test.py --component gqa`: requires HIP and an AMD-compatible `flash_attn`; runs finite forward/backward with the real GQA flash backend.
- `amd_smoke_test.py --component kda|gdn`: requires HIP and official FLA; instantiates the official layer and tests finite forward/backward.
- `amd_full_model_smoke_test.py`: one BF16 training step of the executable 41.1M GQA control, reporting measured elapsed time and allocated memory.

Each script exits with `BLOCKED` when the required device/backend is absent. No script silently falls back to CPU, SDPA, or a homemade recurrence. Hybrid full-model smoke work remains blocked until a faithful official wrapper exists.

## Local fail-closed verification

On this CPU-only host, `python amd/amd_smoke_test.py --component kda` stopped with `BLOCKED: no GPU is visible; this is not an AMD result`, and `python amd/amd_full_model_smoke_test.py --batch-size 1 --sequence-length 16` stopped with `BLOCKED: requires a real AMD ROCm device`. These are expected guard checks, not GPU results.

## Required execution order

1. Confirm AMD device and HIP build.
2. Confirm exact FLA commit/import and logs for actual kernel-backed KDA/GDN calls.
3. Test GQA backend independently; FLA is not a substitute for FlashAttention.
4. Run KDA/GDN state, chunk, reset, and backward tests through an implemented wrapper.
5. Run GQA control full-model step; then parameter-matched hybrid full-model step.
6. Measure memory and end-to-end timing under matched settings before any architecture claim.

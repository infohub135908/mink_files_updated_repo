# Blockers and next actions

## Blocking facts

1. MINK tokenizer and corpus are missing from the bounded search.
2. No MINK production data/training pipeline exists.
3. Official FLA is not installed locally; no KDA/GDN wrapper or parameter-matched hybrid exists.
4. Local hardware is CPU-only; HIP/ROCm/MI300X results are unavailable.
5. An AMD-compatible GQA FlashAttention package has not been pinned or tested.

## Next five actions

1. Locate or explicitly authorize the intended MINK tokenizer and corpus; record hashes, license, and provenance before copying or preprocessing anything.
2. Run the tokenizer audit against that artifact and reconcile its actual vocabulary/special IDs with the GQA configuration.
3. Implement the streaming data/packing/checkpoint interface against the proven corpus, with fixture-based tests before pilot training.
4. On the approved Linux ROCm host, create the pinned FLA environment in `amd_environment_spec.yaml`, then run KDA/GDN and GQA smoke scripts separately.
5. Only after official-module integration, instantiate candidates, match parameters within 1%, run cache/chunk/causality tests, and schedule matched GQA-versus-hybrid pilots.

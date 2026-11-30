# CPU-only validation

## Completed

All below ran on Windows 11, Python 3.14.6, `torch 2.14.0+cpu`, with no CUDA/HIP device.

| Command | Result | What it establishes |
|---|---|---|
| `python tests/test_gqa.py` | PASS | GQA shapes, target count, finite gradients, causal future-suffix isolation |
| `python tests/test_gqa_contracts.py` | PASS | 41M/313M count targets, GQA ratios, token contracts, tied-output design |
| `python tests/test_retrieval_tasks.py` | PASS | Existing generator/code-copy basic checks |
| `python tests/test_retrieval_integrity.py` | PASS | namespace separation, deterministic seed, label mapping, collision rule, answer-only loss |
| `python -m py_compile ...` | PASS | New discovery and AMD scripts parse |

## Not established

No CPU result establishes HIP, ROCm, BF16, FLA kernel correctness, FlashAttention correctness, cache parity of KDA/GDN, AMD memory use, throughput, or language-model quality.

# Audit Test Results

**Execution Environment:**
- OS: Windows 11 (`Windows-11-10.0.26300-SP0`)
- Python: `3.14.6`
- PyTorch: `2.14.0+cpu`
- Pytest: `9.2.0`
- CPU / RAM: Intel Core i7-10700 (8C/16T), 8,322,273,280 bytes (~7.75 GiB) RAM
- Production Repo Baseline: `D:\code\mink` @ `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` (unmodified)

## 1. Automated Pytest Suite Summary

**Command:** `$env:PYTHONDONTWRITEBYTECODE="1"; python -m pytest -v D:\mink_research\mink_prism_total_redesign_20261207\tests`  
**Result (`task-195`):** **28/28 PASS** (`exit code 0`, `53.50s`).

| Test ID | Status | Notes |
|---|---|---|
| `unit/test_basic_correctness.py` (9 tests) | **PASS** | Exact param counts (`37,752`, `41,083,906`, `313,248,660`), fwd/bwd/opt, `chunk==seq`, `sdpa==math`, `flash_attn` fail-closed, chunked loss parity, defensive token checks, batch independence, SHA-256 checkpointing, read-only MINK tokenizer |
| `causality/test_strict_causality.py` (6 tests) | **PASS** | Suffix perturbation passed at lengths `16, 32, 64, 128, 256`; irregular chunked streaming `(17,15,32)` == full forward; future-chunk isolation |
| `memory/test_memory_integrity.py` (2 tests) | **PASS** | KRAM write/read/delta-overwrite/saturation (`T=256 >> dh=8`), batch state isolation, reset, mid-sequence `PRAXISState` disk serialization |
| `retrieval/test_synthetic_retrieval.py` (1 test) | **PASS** | All 10 randomized retrieval protocols (delayed copy, variable-delay copy, unique assoc, multi-KV, distractor-heavy 32, dist 90, repeated, collision, once-only, code-path copy) |
| `numerical/test_numerical_stability.py` (4 tests) | **PASS** | 8-layer 3-seed stability + CPU `bfloat16` forward/backward finite outputs & grads |
| `learning/test_learning_gates.py` (3 tests) | **PASS** | Tiny overfit, `>=98%` delayed copy, `>=95%` held-out `unique_associative`, `>0.5` nats held-out validation drop on MINK-tokenized technical text |
| `regression/test_regression.py` (3 tests) | **PASS** | Scaled `QK-RMSNorm` guard, missing `shared_kv` guard, token-by-token `KeyCtx` streaming boundary parity |

## 2. Blocked / Not Run Hardware Audits
- **MI300X ROCm FlashAttention-2 & BF16 kernel parity:** **BLOCKED** (no AMD GPU hardware available locally; `cuda.is_available() == False`).
- **41M / 313M multi-thousand-step real-corpus training:** **BLOCKED** (CPU + 8 GB RAM environment cannot execute 300M / 30B-token training).

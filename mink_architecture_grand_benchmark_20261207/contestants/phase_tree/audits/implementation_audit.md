# Implementation Audit

## 1. Production-Protection Verification
- Production repository `D:\code\mink` was **never modified**; all reads were strictly read-only and Python executions used `-B` / `PYTHONDONTWRITEBYTECODE=1`.
- Untouched baseline control (`gqa_model.py`, SHA-256 `09CD0E452B85CF2BCB725036C0E069BCB81E1C8277282488AA87C5774A2D7C00`; `retrieval_tasks.py`, SHA-256 `5BE4109E8081833554EDAF7367691EAAF889012A2DEA94196E74C56AD99CCC56`) copied into `src/baseline/` for isolated benchmarking.

## 2. Implemented Codebase Inventory
- `src/operations/kram_ops.py`: `RMSNorm`, `apply_rope` (arbitrary `pos_offset`), `SwiGLU`, `LowRankKeyContext` (with streaming `prev_u`), `sequential_kram`, `chunk_kram` (WY parallel, FP32 log-decay & FP32 `solve_triangular`).
- `src/memory/praxis_blocks.py`: `KRAMBlock`, `AnchorGQABlock` (KV-producing and KV-shared), `KRAMLayerState`, `AnchorLayerState`.
- `src/model/config.py`: `PRAXISConfig`, `praxis_313m_config`, `praxis_41m_pilot_config`, `praxis_tiny_config`, JSON serialization.
- `src/model/praxis_model.py`: `PRAXISModel`, `PRAXISState`, `next_token_loss_chunked`, `expected_parameter_count`, `parameter_count`.
- `src/training/trainer.py`: Reproducible seed setup, cosine LR with warmup, `train_lm_steps`, SHA-256 verified checkpoint save/load/restore.
- `src/utilities/tokenizer_adapter.py`: Read-only interface to `D:\code\mink\tokenizer\src\mink_tokenizer` (`ByteBPETokenizer`) and local technical text loader.
- `src/utilities/profiling.py`: RSS/environment metadata collector and analytical FLOP estimators.

## 3. Contract & Code Quality Checks
- **Tied embeddings:** Single `embedding.weight` parameter leaf verified (`count == 1`).
- **Fail-closed FlashAttention:** `backend="flash_attn"` raises `RuntimeError` when `flash_attn` is unavailable (never silently falls back).
- **Defensive token-ID validation:** Rank, `torch.long` dtype, `max_context`, and `[0, vocab_size)` bounds validated on CPU before embedding lookup.
- **No GPU claims fabricated:** All executed runs are CPU (`i7-10700`, PyTorch `2.14.0+cpu`, 8 GB DDR4). MI300X behavior is documented exclusively as an analytical plan.

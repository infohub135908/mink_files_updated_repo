# Model-Tokenizer Contract Report

**Status:** CONTRACT_VIOLATION_PERSISTS

**Model vocab:** 48000
**Model params (313M):** 313,467,904 (actual 313,467,904) match=True
**Model params (41M pilot):** 41,103,872 (actual 41,103,872) match=True
**Tied embeddings:** True
**Production tokenizer:** False

## Tokenizer Artifacts

- byte_bpe_synthetic_v512.json: vocab=None sha256=12ac4febc9c17ab0...
- mink_hbt_synthetic_v512.json: vocab=None sha256=1555b39ca0a9a51e...
- mission_b_synthetic_v512.json: vocab=None sha256=dd6852bb07f6cd84...

## Integration Test (Standard vs Chunked Loss)

- Loss equivalence: True
- Grad equivalence: True
- Tied embedding preserved: True
- Standard loss: 32.11053467
- Chunked loss: 32.11053467
- Note: Small CPU integration test only; not a full training run.

## Tokenizer Contract Checks

- Total: 34
- Passed: 34
- Artifact: byte_bpe_synthetic_v512.json (sha256=12ac4febc9c17ab0...)

## Blockers

- No production tokenizer trained; all artifacts are synthetic vocab 512.

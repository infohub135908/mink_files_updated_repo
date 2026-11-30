# Tokenizer audit

## Status: BLOCKED

No MINK tokenizer was discovered in the bounded search. Consequently all claims about a 48,000-token MINK vocabulary remain **UNVERIFIED configuration assumptions**, not tokenizer facts.

## Verified facts

- `mink_final_validation/src/gqa_model.py` creates embeddings and tied output logits with `config.vocab_size`.
- `mink_313m_config()` and `mink_41m_pilot_config()` specify `vocab_size=48000`.
- The control model now rejects non-`torch.long`, rank-invalid, negative, and out-of-range token IDs; `tests/test_gqa_contracts.py` passed.
- `scripts/validate_tokenizer.py D:\code\mink` returned `MISSING`.

## Non-MINK candidates

`D:\code\gpt-nano\checkpoints\tokenizer.json` exists (44,164 bytes, SHA-256 `F40A0D17B49E46F7BAFFEACE74C8CA82C98C731BA57431DD9C0698784425FB15`), but its provenance is GPT-Nano and no evidence ties it to MINK. It was not substituted or imported.

## Required before language-model training

1. Identify or create a versioned MINK tokenizer artifact and its training configuration.
2. Record exact vocabulary size, special-token IDs, normalization, UTF-8 behavior, BOS/EOS/pad/unknown semantics, and SHA-256.
3. Run deterministic round-trip tests covering code, paths, identifiers, hexadecimal values, shell, JSON, and mathematical text.
4. Only then set the control model vocabulary to the tokenizer's verified size (or regenerate compatible model configurations).

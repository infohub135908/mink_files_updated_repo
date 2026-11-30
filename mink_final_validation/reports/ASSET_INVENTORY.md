# MINK asset inventory

## Verdict

**PARTIALLY VERIFIED.** The bounded searches found no MINK tokenizer, training corpus, production data loader, or production trainer. They did find existing MINK validation code and separately located Microcore/GPT-Nano candidates; neither has evidence of being a MINK asset.

## Search scope and evidence

Executed on 2026-11-29:

- `D:\code\mink` — repository and all continuation directories.
- `D:\code` — bounded filename search excluding `.git`, virtual environments, package caches, and `node_modules`.
- `D:\data` and `D:\datasets` — both absent.
- `C:\Users\user\Documents\Codex`, `C:\Users\user\Desktop\local-llms`, and `C:\Users\user\Desktop\AI` — bounded filename search; no MINK asset found.

`scripts/inspect_assets.py` generated `asset_manifest.json` without reading corpus bodies. Its recorded candidates are file-existence evidence only.

| Asset | Classification | Evidence | MINK relationship |
|---|---|---|---|
| MINK tokenizer | MISSING | `validate_tokenizer.py D:\code\mink` reported `MISSING`; no standard tokenizer artifact found | None established |
| MINK corpus/shards | MISSING | No `.jsonl`, `.parquet`, Arrow, indexed binary, or manifest in the MINK workspace | None established |
| MINK production loader/trainer | MISSING | Existing `src/train_eval.py` is a synthetic task runner, not a corpus loader/trainer | None established |
| MINK control/evaluation code | CONFIRMED_ASSET | `mink_final_validation/src/gqa_model.py`, `retrieval_tasks.py`, and CPU tests exist | Confirmed MINK engineering artifact |
| Microcore revision 7.3 JSONL files and manifest | CONFIRMED_ASSET | Existing files under `D:\code\microcore_repo`; 9 filtered JSONL files total 1,030,140 bytes / 74 lines | UNVERIFIED; no `mink` reference found |
| GPT-Nano tokenizers/trainers | CONFIRMED_ASSET | Existing `D:\code\gpt-nano\checkpoints\tokenizer.json` and training files | UNVERIFIED; no `mink` reference found |

The Microcore pilot manifest itself says `status: NOT_READY` and identifies its own tokenizer as provisional / blocking. It is therefore neither a MINK tokenizer nor a ready MINK corpus.

## Safety note

The inspection did not copy, convert, deduplicate, print, or upload corpus records. Dataset samples were checked only for structural schema, malformed JSON, and empty lines.

# MICROCORE Revision 7 — Audit Scripts

This directory contains reusable Python scripts for the MICROCORE dataset audit pipeline.

## Scripts

### 1. `inventory.py` — Input Inventory
Inventories all Revision 6 input files with SHA256 hashes, parse status, and metadata.

```bash
python inventory.py
```
Outputs: `../input_inventory.csv`

### 2. `validate.py` — Final Validation
Runs all mandatory §16 checks:
- Arithmetic checks (category sums, language sums, downstream budgets)
- Inclusion checks (no selected dataset fails hard gates)
- Consistency checks (manifests agree, rejected not in selected, evidence refs present)
- Independent recalculation (language/domain totals, selection counts)

```bash
python validate.py
```
Outputs: `../MICROCORE_REV7_FINAL_VALIDATION.md`

### 3. `token_count.py` — Token Counting
Streams samples from Hugging Face datasets and counts tokens using tiktoken.

```bash
python token_count.py --dataset HuggingFaceFW/fineweb-edu --config sample-10BT --sample-size 100 --output sample_tokens.csv
```

Requires: `datasets`, `tiktoken`

### 4. `deduplicate.py` — Deduplication
Implements exact hash and MinHash LSH near-deduplication.

```bash
# Exact deduplication
python deduplicate.py --input records.jsonl --method exact --output-unique unique.jsonl --output-dupes dupes.jsonl

# MinHash near-deduplication (Jaccard ≥ 0.9)
python deduplicate.py --input records.jsonl --method minhash --threshold 0.9 --output-unique unique.jsonl --output-dupes dupes.jsonl
```

Requires: `datasketch`, `xxhash`

### 5. `licence_audit.py` — Licence Audit
Checks dataset licences against allowlist/denylist per §6.3.

```bash
# Audit from CSV list
python licence_audit.py --input ../MICROCORE_REV7_UNVERIFIED_CANDIDATES.csv --output licence_results.csv

# Audit single dataset
python licence_audit.py --dataset bigcode/the-stack-v2
```

Requires: `datasets`, `huggingface_hub`

## Installation

```bash
pip install datasets tiktoken datasketch xxhash huggingface_hub
```

## Usage in Pipeline

These scripts are designed to be run in the Rev 7 execution order (Phases 1-14):

1. **Phase 1 (Inventory)**: `python inventory.py`
2. **Phase 7 (Data Inspection)**: `python token_count.py` for each candidate
3. **Phase 9 (Deduplication)**: `python deduplicate.py` on selected sources
4. **Phase 6 (Hard Gates)**: `python licence_audit.py` on all candidates
5. **Phase 13 (Validation)**: `python validate.py`

## Safety Notes

- All scripts are **read-only** on input data
- Outputs written to `../` (MICROCORE_REVISION_7 root)
- No scripts delete or overwrite original input files
- Scripts use streaming/bounded sampling for large datasets
- Resumable: token_count and deduplicate support checkpointing via output files

## Configuration

Audit parameters (thresholds, allowlists, etc.) are defined in `../MICROCORE_REV7_AUDIT_CONFIG.json`.
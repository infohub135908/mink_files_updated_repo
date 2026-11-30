# MINK native tokenizer research package

Run from `D:\code\mink`:

```powershell
$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tests\test_algorithms.py
python tokenizer\tests\test_correctness.py
python tokenizer\tests\test_determinism.py
python tokenizer\tools\train_tokenizer.py --candidate hbt --vocab-size 512 --output tokenizer\artifacts\mink_hbt_synthetic_v512.json
python tokenizer\tools\benchmark_tokenizer.py --vocab-size 512 --output tokenizer\reports\TOKENIZER_COMPARISON.csv
```

This package uses only `tokenizer/corpus/fixtures/technical_fixture.jsonl`. It does not read GPT-Nano or Microcore files. The resulting vocabulary is a synthetic research artifact, not a production tokenizer.

## Storage (format v3)

The storage layer writes a fixed-width `index.off` random-access index, uses a
disk-backed uniqueness catalog while writing, verifies resume prefixes
sequentially, and locks writers with OS file locks. See
`reports/STORAGE_ARCHITECTURE.md`, `reports/MISSION_A2_REPORT.md`, and
`reports/MISSION_A2_TEST_MATRIX.md`.

```powershell
cd D:\code\mink\tokenizer
python -m pytest -q
```

## Native byte-BPE training prototype

`mink_tokenizer.training` provides an ordered-document corpus interface,
deterministic incremental training, and verifiable canonical-JSON artifacts.
It does not use an external tokenizer implementation or pretrained data.

```powershell
$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tools\train_bpe_corpus.py --documents 64 --doc-bytes 4096 `
    --vocab-size 512 --output tokenizer\artifacts\mission_b_synthetic_v512.json
python tokenizer\tools\train_bpe_corpus.py --verify-only `
    --output tokenizer\artifacts\mission_b_synthetic_v512.json
python tokenizer\tests\test_bpe_training.py
```

Training keeps the corpus and occurrence indexes in memory. It is a validated
prototype, not a production streaming trainer. See `reports/MISSION_B_REPORT.md`.

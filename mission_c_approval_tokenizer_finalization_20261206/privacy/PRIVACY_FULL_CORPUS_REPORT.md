# MINK Full-Corpus Privacy Scan Report (v4)

**Status:** COMPLETE_FULL_CORPUS_CONTEXTUAL
**Detector:** mink-privacy-scan-4.0.0
**Coverage:** FULL_CORPUS_CONTEXTUAL

## Corpus
- Datasets: 42
- Records: 6,973,883
- UTF-8 Bytes: 44,592,208,994

## Totals
- Records scanned (full census): 6,973,883
- Records contextually classified: 6,973,883
- Flagged records: 615,224
- Strong eval records: 6,903

## Heuristic Hints (Full Corpus)
- email_records: 597,956
- ipv4_records: 74,754
- phone_like_records: 181,313
- ssn_like_records: 352

## Top Secret/Credential Keywords

## Contextual Classification Counts
- PROBABLE_PERSONAL: 423,119
- PUBLIC_ORGANIZATIONAL_CONTACT: 171,736
- AMBIGUOUS: 36,643
- FALSE_POSITIVE: 35,990
- SYNTHETIC_OR_EXAMPLE: 26,813
- CONFIRMED_SECRET: 13,065
- CONFIRMED_PAYMENT_DATA: 1,626

## Actions
- QUARANTINE_RECORD: 450,781
- RETAIN_PENDING_JUSTIFICATION: 164,443

## Benchmark Indicators
- BENCHMARK_MENTION: 113,091
- STRONG_EVAL_RECORD: 6,903

## Limitations
- Detector is heuristic; human privacy approval is required.
- No sensitive value is stored; only record hashes, rule ids and classes.
- Contextual classification covers all records if status is COMPLETE.
- Residual risk: detection cannot be perfect; false negatives possible.

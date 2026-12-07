# MINK Eligible Corpus Manifest V2 (Correction Release)

Generated: `2026-12-07T11:58:56Z`  
Status: **BLOCKED_NO_ELIGIBLE_CORPUS** — training ready: **NO**

## Why the allowlist is empty

| Gate | State | Evidence |
|---|---|---|
| Licence A-01..A-05 | PENDING | 42 acquired datasets, 0 approved |
| Privacy A-06 | PENDING | 42/42 scanned; 615,224 flagged; no policy approval |
| Benchmark A-07 | PENDING | 7,257-record conservative reservation; no authoritative suite |
| Tokenizer A-08 | PENDING | production tokenizer does not exist |
| Final acceptance A-10 | PENDING | blocked by A-01..A-09 |

No record is eligible. The final training allowlist is a header-only CSV.

## Dataset accounting

- Promoted clean corpus: **6,973,883 records / 44,592,208,994 UTF-8 bytes**.
- Logical post-licence-filter corpus: **6,973,861 records / 44,591,876,066 UTF-8 bytes**.
- Record exclusions still required before training: **22 SCI-021 rows /
  332,928 bytes**.
- Privacy flags (over promoted clean): **615,224** —
  450,781 quarantine + 164,443 retain-pending-justification.
- Strong-evaluation reservations: **7,257** across
  13 datasets.

## Critical SCI-021 warning

The promoted `MINK-SCI-021.clean.jsonl.gz` still contains **234** rows. The corrected
filter retains **212** rows and excludes **22** rows (20 noncommercial + 1 licence
text + 1 unmapped; 332,928 UTF-8 bytes). A-04 must approve the filter, and training
must remove the 22 hashes in `SCI_021_EXCLUDED_RECORD_HASHES.csv` before any use.
The manifest does **not** modify immutable clean data.

## Per-dataset gates

All 42 datasets are listed in `DATASET_GATE_MATRIX.csv` with licence, filter,
privacy, benchmark, tokenizer, and final-acceptance states, plus explicit blocking
reasons. No dataset is marked cleared or eligible.

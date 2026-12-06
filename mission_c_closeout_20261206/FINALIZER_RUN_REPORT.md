# Finalizer Run Report (isolated)

**Date:** 2026-12-06
**Original finalizer:** `D:\mink_mission_staging\scripts\phase_jk_finalize.py` (preserved, unmodified)
**Isolated copy:** `scripts/phase_jk_finalize_isolated.py` — the **only** change is `OUT_DIR`, redirected to `finalizer_run/`.
**Original corpus CSV:** `MINK_FINAL_UNIQUE_DATASET_CORPUS.csv` — not overwritten.
**Result:** reproduced the original finalizer exactly; all six outputs are byte-identical.

---

## 1. Run

The finalizer was executed against the authoritative inputs (130-candidate inventory,
exclusion ledger, licence registry, phase-F dispositions, recovered clean outputs) and
wrote only into `finalizer_run/`.

## 2. Outputs and byte-identity

| Output | Original SHA-256 | Isolated | Match |
|---|---|---|---|
| `MINK_DATASET_AUDIT_EVIDENCE.json` | `9dd0e66c…` | same | **MATCH** |
| `MINK_DATASET_EXCLUSION_LEDGER.json` | `0f66e6dc…` | same | **MATCH** |
| `MINK_FINAL_CORPUS_README.md` | `b62d36e1…` | same | **MATCH** |
| `MINK_FINAL_CORPUS_TOTALS.json` | `6c8a1aa5…` | same | **MATCH** |
| `MINK_FINAL_UNIQUE_DATASET_CORPUS.csv` | `4a9fe471…` | same | **MATCH** |
| `MINK_GLOBAL_DEDUP_REPORT.json` | `ac048cfd…` | same | **MATCH** |

6 / 6 byte-identical. The isolated run changes nothing in the authoritative outputs.

## 3. Reconciliation produced

- Original candidates: **130**
- Canonical source families: **100**
- Accepted: **0**
- Excluded: **46**
- Unresolved: **84**
- Reconciles exactly: `0 + 46 + 84 = 130`.

Classification breakdown (unchanged):

| Classification | Count |
|---|---:|
| PENDING_TOKENIZATION | 42 |
| PENDING_FULL_DOWNLOAD | 42 |
| EXCLUDED_CONSENT_REQUIRED | 12 |
| EXCLUDED_LICENSE_UNCLEAR | 10 |
| EXCLUDED_LOW_QUALITY | 7 |
| EXCLUDED_DUPLICATE | 4 |
| EXCLUDED_UNAVAILABLE | 4 |
| EXCLUDED_AUTHENTICATION_REQUIRED | 3 |
| EXCLUDED_IRRELEVANT | 3 |
| EXCLUDED_LICENSE | 2 |
| EXCLUDED_HTTP_FAILURE | 1 |
| **Total** | **130** |

## 4. Phase-F totals

- Fully processed datasets: **42**
- Unique retained rows: **6,973,883**
- Unique retained UTF-8 bytes: **44,592,208,994**
- Final accepted MINK tokens: **0** (`NOT_MEASURED`; no production tokenizer).

## 5. Corpus CSV

`MINK_FINAL_UNIQUE_DATASET_CORPUS.csv` remains **header-only (0 data rows)**. This is
correct: zero datasets are accepted for training, so zero rows may be written.

## 6. Why the labels are unchanged

The 42 `PENDING_TOKENIZATION` entries are **not** changed to accepted. Their licence,
privacy, benchmark and tokenizer gates are still open. `PENDING_TOKENIZATION` is the
generic label the original finalizer emits for ingested-but-unaccepted datasets; the
closeout resolves each one explicitly in `CANDIDATE_DISPOSITION_RECONCILIATION.csv`
and `SCI_010_FINAL_DISPOSITION.md` without inflating acceptance.

## 7. Verdict

**Finalizer reproduced faithfully; acceptance counts intentionally unchanged; no
original deliverable modified.**

# MINK Final Corpus — README (Mission C Closeout)

**Status:** `BLOCKED_PENDING_APPROVALS`
**Training-ready:** **NO**
**Machine-readable manifest:** `FINAL_CORPUS_MANIFEST.json`
**Token accounting:** `MINK_TOKEN_ACCOUNTING.json` / `MINK_TOKEN_ACCOUNTING.csv`
**Date:** 2026-12-06

---

## 1. What this corpus is

This is the recovered, quality-filtered, globally deduplicated technical corpus from
Mission C. It contains **42 acquired datasets** — **41** with non-empty text and **1**
(`MINK-SCI-010`) that is unsupported biological sequence with zero ingested rows.

It is **not** an approved training corpus. **0 datasets are accepted for training**
because the legal, privacy, benchmark and tokenizer gates are open.

## 2. Headline numbers (measured)

| Metric | Value |
|---|---:|
| Source candidates reconciled | 130 |
| Canonical source families | 100 |
| Acquired datasets | 42 |
| Non-empty datasets | 41 |
| Unsupported datasets | 1 |
| Raw records inspected | 8,292,432 |
| Quality-filtered records | 8,154,098 |
| Globally unique retained records | 6,973,883 |
| Unique retained UTF-8 bytes | 44,592,208,994 |
| Records with secrets redacted upstream | 2,809 |
| **Datasets accepted for training** | **0** |
| **MINK tokens measured** | **NOT_MEASURED** |

`44,592,208,994` UTF-8 bytes is **provisional non-vocabulary accounting**. It is not a
token count.

## 3. Candidate reconciliation (must stay exact)

```
130 = 0 accepted + 46 excluded + 84 unresolved
```

The 42 ingested-but-unaccepted datasets keep the generic `PENDING_TOKENIZATION` label
only in the original finalizer ledger; the closeout resolves each explicitly in
`CANDIDATE_DISPOSITION_RECONCILIATION.csv`.

## 4. Source-level filters applied

| Dataset | Filter | Excluded | Retained |
|---|---|---|---:|---:|
| `MINK-LOCAL-001` | Component filter — GPL `git/commit.c` removed | 1 component (62,349 B) | 8 records |
| `MINK-LOW-006` | Per-row SPDX allowlist (`mit`, `apache-2.0`, `bsd-3-clause`) | 55 GPL-3.0 rows (245,800 B) | 4,517 rows |
| `MINK-SCI-021` | Mixed-license filter — 20 NEC noncommercial files removed | 20 noncommercial (330,274 B) + 1 licence text + 1 unmapped | 212 records |

All three filters pass a zero-leakage hash test. Details in
`LOCAL_001_COMPONENT_FILTER_REPORT.md`, `LOW_006_PER_ROW_LICENSE_REPORT.md`,
`SCI_021_ATTRIBUTION_VERIFICATION.md`.

## 5. Notices to preserve in any downstream package

**SCI-021 / PDEBench** — the MIT notice must travel with any redistributed subset:

- Licence text: `staging/SCI-021_notice_pack/PDEBench-LICENSE.txt`
  (SHA-256 `53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9`)
- Attribution: `staging/SCI-021_notice_pack/ATTRIBUTION.md`
  (SHA-256 `d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400`)

The 20 excluded NEC files are **never** part of any subset.

## 6. Exclusions to keep

- `MINK-SCI-010` — raw genomic FASTA/TSV, no parser, contributes 0 rows and 0 bytes.
- 88 source candidates were never acquired and are **held**, not accepted.
- Strong benchmark-marker records are listed in `BENCHMARK_EXCLUSION_MANIFEST.csv`
  with action `HOLD_FOR_EVAL_REVIEW`.
- Flagged privacy records are listed in `PII_REDACTION_MANIFEST.csv` and are quarantined.

## 7. Token accounting

There is **no** production MINK tokenizer. Therefore:

- all token totals are `NOT_MEASURED`;
- `cl100k_base`, GPT-Nano, synthetic v512 and estimated ratios are forbidden substitutes;
- the finalizer's `final_accepted_mink_tokens = 0` is correct and must not be replaced
  with an estimate.

See `TOKENIZER_FINALIZATION_REPORT.md` and `MODEL_TOKENIZER_CONTRACT_REPORT.md`.

## 8. How to read `FINAL_CORPUS_MANIFEST.json`

Each dataset entry records: `records`, `utf8_bytes`, `license_verdict`,
`license_preliminary`, `source_filter`, `privacy_status`, `benchmark_status`,
`mink_tokens` (`null`), `token_status` (`NOT_MEASURED`), `included_in_training_corpus`
(`false`), and the reason.

`included_in_training_corpus` is `false` for every dataset because no approval exists.
Flip it only after the corresponding approval in `HUMAN_APPROVAL_REGISTER.csv` is
recorded.

## 9. What must happen before this corpus is usable

1. Approve legal register items A-01 … A-05.
2. Approve the privacy policy (A-06) and clear or exclude quarantined records.
3. Supply/approve the authoritative evaluation manifest and decontaminate (A-07).
4. Train and freeze a production tokenizer at the model's vocabulary (A-08).
5. Accept residual risks (A-09) and give final corpus acceptance (A-10).
6. Re-run the finalizer and validator on the accepted corpus.

Until then this README describes a **verified-content, unapproved** corpus.

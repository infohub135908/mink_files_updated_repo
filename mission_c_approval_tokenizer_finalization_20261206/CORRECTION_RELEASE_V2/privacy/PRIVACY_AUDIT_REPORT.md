# MINK Privacy Audit (Correction Release V2)

Generated: `2026-12-07T12:01:43Z`  
Detector: `mink-privacy-scan-4.0.0` (full corpus)  
Policy approval: **PENDING A-06** — privacy clearance **BLOCKED**

## Validation of the completed v4.0 scan

- Datasets completed: **42/42**.
- Records scanned: **6,973,883**; UTF-8 bytes: **44,592,208,994**.
- Privacy part files: **42/42**;
  benchmark part files: **42/42**.
- Per-dataset flagged row counts match scan state: **True**.
- Aggregate summary matches state: **True**; actions reconcile: **True**.
- Detector versions in output: `{'mink-privacy-scan-4.0.0': 615224}`; abandoned `.tmp` files: **0**.
- Independent clean-corpus integrity pass: **PASS**
  (records/bytes/SHA-256 and flagged/benchmark hash membership).

## Unique-record accounting (corrected)

| Population | Count |
|---|---:|
| Quarantined records | 450,781 |
| Retain-pending-justification records | 164,443 |
| **Unique flagged records** | **615,224** |
| Retained records with no privacy action | 6,358,659 |
| **Total records** | **6,973,883** |

Reconciliation: `450,781 + 164,443 = 615,224`;
`615,224 + 6,358,659 = 6,973,883`.

**Dominant-class counts are unique records**: {"AMBIGUOUS": 15696, "CONFIRMED_PAYMENT_DATA": 1610, "CONFIRMED_SECRET": 12968, "PROBABLE_PERSONAL": 420507, "PUBLIC_ORGANIZATIONAL_CONTACT": 164443}.  
**Per-rule class hits are not unique records**: {"PROBABLE_PERSONAL": 423119, "PUBLIC_ORGANIZATIONAL_CONTACT": 171736, "AMBIGUOUS": 36643, "FALSE_POSITIVE": 35990, "SYNTHETIC_OR_EXAMPLE": 26813, "CONFIRMED_SECRET": 13065, "CONFIRMED_PAYMENT_DATA": 1626}
(total 708,992). The difference is multi-rule/class overlap. V4 did not
store all classes per record, so unique records with multiple *classes* is
`NOT_MEASURED_IN_V4_OUTPUT`; records with multiple *rules*: **53,452**.

## Match-limit audit

V4 stopped at 200 matches per record and did not record whether the limit was
hit. A full regex census is **SAMPLED_NOT_FULL_CENSUS** (measured throughput
~0.8–1.0 MB/s would require ~14 hours). The targeted sample measured
**910** records across all datasets;
maximum observed matches: **170**;
datasets with the limit reached in sample: **none**.
The corrected v4.1 detector removes the 200-match truncation (10,000 hard cap)
and records `match_count`, `match_limit_200_reached`, and
`classification_complete` per record. A v4.1 full-corpus census remains required
before any future privacy clearance; no claim is made that v4.1 ran on the corpus.

## Benchmark terminology

- Non-strong records with benchmark indicators: **113,091**.
- Strong-evaluation records: **6,903**.
- Total unique records with any benchmark indicator: **119,994**.
- Per-indicator record counts and actual mention counts: `NOT_MEASURED` in v4 output.

## Quarantine vs redaction

`redacted_output_sha256` is empty for all 615,224 privacy rows. The scan
proves classification and action recording, **not** production of a redacted
training artifact. No redacted corpus was manufactured.

## High-flag-rate triage

| Dataset | Records | Flagged | Rate | Strong eval | Top rules (flagged records) |
|---|---:|---:|---:|---:|---|
| MINK-AG-002 | 67,075 | 67,075 | 100.0% | 177 | EMAIL (67,074), IPV4 (10,942), PASSWORD_ASSIGN (2,727) |
| MINK-SEC-004 | 433,155 | 416,792 | 96.2% | 0 | EMAIL (416,600), IPV4 (27,082), PASSWORD_ASSIGN (10) |
| MINK-AG-004 | 6,653 | 2,612 | 39.3% | 6,652 | IPV4 (2,032), SESSION_COOKIE (474), CARD (345) |
| MINK-AG-013 | 239 | 88 | 36.8% | 1 | EMAIL (84), IPV4 (15), CARD (8) |

These are aggregate, metadata-level reviews. The samples recorded in
`PRIVACY_AUDIT_REPORT.json` contain only record hashes and rule IDs. No sensitive
values are printed. High rates are consistent with source code, security
documentation, and agent trajectories containing many emails/IPs; they are not
proof of personal data, and they are **not** downgraded. Conservative quarantine
remains until the privacy owner reviews A-06.

## Regression

The 23 v4 fixtures pass **23/23**.
Seven new v4.1 integrity tests cover missing/invalid SHA-256, malformed JSON,
empty text, Unicode, >200 matches, multiple/conflicting classes, duplicate
hashes, atomic output, checkpoint state, and count reconciliation.

## Status

Scan outputs reconciled with documented limitations. A-06 remains pending; no
privacy clearance is claimed.

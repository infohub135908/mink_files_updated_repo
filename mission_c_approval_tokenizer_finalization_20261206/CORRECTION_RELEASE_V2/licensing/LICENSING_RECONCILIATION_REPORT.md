# MINK Licensing Reconciliation (Correction Release V2)

Generated: `2026-12-07T11:52:19Z`

## Candidate accounting

| Category | Count |
|---|---:|
| Total candidates | 130 |
| Accepted | 0 |
| Excluded / not acquired | 46 |
| Held / unresolved | 84 |
| **Arithmetic** | **0 + 46 + 84 = 130** |

Status counts: { "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL": 3, "EXCLUDED": 26, "INSUFFICIENT_LICENSE_EVIDENCE": 42, "LEGAL_REVIEW_REQUIRED": 38, "NOT_ACQUIRED": 20, "UNSUPPORTED_FORMAT": 1 }

Acquired datasets: **42** (41 non-empty + 1 unsupported
`MINK-SCI-010`). Candidates not acquired: **88**. Candidate
acquisition status, licence review status, and training eligibility are separate.

## Evidence

- Evidence rows: **109**; sources with evidence: **37**.
- Size and SHA-256 independently verified for **109/109** rows.
- Local primary licence evidence: **37** acquired sources.
- No local licence file: **5** acquired sources.

### Acquired sources with no local licence file

- **MINK-CODE-003** — Common Pile: Stack v2 HTML Filtered; claimed: Blue Oak Council Permissive Licenses (per-row metadata.license); status: `LEGAL_REVIEW_REQUIRED`; action: Obtain authorized human legal sign-off before training acceptance.
- **MINK-CODE-023** — IBM/Project_CodeNet Tooling Repo; claimed: Apache License 2.0; status: `LEGAL_REVIEW_REQUIRED`; action: Obtain authorized human legal sign-off before training acceptance.
- **MINK-LOW-009** — Muni.cz Shell Commands Dataset; claimed: CC BY 4.0; status: `LEGAL_REVIEW_REQUIRED`; action: Obtain authorized human legal sign-off before training acceptance.
- **MINK-SCI-025** — fastai/numerical-linear-algebra; claimed: CC BY 4.0; status: `LEGAL_REVIEW_REQUIRED`; action: Obtain authorized human legal sign-off before training acceptance.
- **MINK-SEC-011** — AuditLogsBench (aanand300/auditlogsbench); claimed: MIT License; status: `LEGAL_REVIEW_REQUIRED`; action: Obtain authorized human legal sign-off before training acceptance.

These remain in legal review. A remote dataset-card claim is not upgraded to a
local licence grant. No licence file was fabricated.

## Mixed-licence filters

All **8** expected artifacts match their expected SHA-256 and are byte-identical
to the Mission C closeout. Filter leak tests operate on the actual filtered
record hashes:

| Source | Retained | Excluded | Leak test |
|---|---:|---:|---|
| LOCAL-001 | 8 records / 670,471 bytes | 1 GPL component | PASS |
| LOW-006 | 4,517 records / 36,116,924 bytes | 55 GPL-3.0 rows | PASS |
| SCI-021 | 212 records / 379,911 bytes | 22 rows (20 NC, 1 licence text, 1 unmapped) | PASS |

The actual LOCAL-001 retained size is **670,471 UTF-8 bytes**, not approximately
1.1 MB. LOW-006 retains 4,517 rows (4,249 MIT + 208 Apache-2.0 + 120 BSD-3-Clause
raw rows, minus 60 quality/dedup drops and 55 GPL-3.0 exclusions). SCI-021 retains
210 repository-MIT-default records plus 2 explicit-MIT records; repository-level
MIT does not prove file-level coverage for all 212.

## Status

**Reconciled, pending A-01–A-05.** No legal review is marked complete and no
approval is inferred.

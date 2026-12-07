# MINK Correction Release V2

Generated: `2026-12-07T12:18:40Z`  
Status: **COMPLETE_FAIL_CLOSED — BLOCKED_PENDING_APPROVALS**  
Training authorized: **NO**

This release corrects the MINK corpus approval/privacy/evaluation/finalizer
package without re-downloading data, re-running global dedup, rebuilding a
tokenizer from arbitrary data, or modifying MINK production architecture.

## Quick status

- All **10** approvals A-01..A-10: **PENDING**.
- Final training allowlist: **empty (0 records)**.
- Promoted clean corpus: **6,973,883 records / 44,592,208,994 UTF-8 bytes**.
- Logical licence-filtered corpus: **6,973,861 / 44,591,876,066**.
- SCI-021: **212 retained / 22 excluded**; promoted clean still has 234 rows.
- Privacy flags: **615,224** (450,781 quarantine + 164,443 retain-pending).
- Evaluation reservations: **7,257** (6,903 v4 + 354 v3-only).
- Production tokenizer: **NONE**; MINK tokens: **NOT_MEASURED**.

## Layout

| Path | Contents |
|---|---|
| `approval/` | corrected decision packet, register, status (all pending) |
| `eligible_corpus/` | 42-dataset gate matrix, empty allowlist, SCI-021 exclusion hashes |
| `evaluation/` | V3∪V4 reservation union, manifest V2, reconciliation |
| `finalizer/` | finalizer V2 run, 42 decisions, independent validator report |
| `licensing/` | candidate/evidence/filter reconciliation |
| `privacy/` | privacy audit, integrity audit, match-limit sample, per-dataset summaries |
| `scripts/` | reproducible builders, corrected v4.1 scanner, validator |
| `tests/` | privacy fixtures and v4.1 integrity tests |
| `tokenizer/` | model/tokenizer contract, experiment plan, status |
| `RELEASE_INTEGRITY_REPORT.md` | protected-asset and release summary |
| `FINAL_MISSION_REPORT.md` | defects, corrections, evidence, verdict |

## Verify

```powershell
python CORRECTION_RELEASE_V2/scripts/independent_validator_v2.py
python CORRECTION_RELEASE_V2/tests/test_privacy_integrity_v41.py
```

The release manifest is `SHA256_MANIFEST.txt` (generated last). It excludes
itself and the validator reports, which are self-referential verification
artifacts.

## Important warnings

- **Privacy scan complete ≠ privacy cleared.**
- **Licence evidence collected ≠ licence approved.**
- **Evaluation reservation ≠ authoritative benchmark.**
- **v4.1 match-limit full census is NOT_RUN.**
- **SCI-021 must have its 22 excluded hashes removed before training.**

Do not train on the promoted clean corpus. It is a recovery artifact, not an
approved corpus. No approval is inferred by this release.

# MINK Correction Release V2 — Release Integrity Report

Generated: `2026-12-07T12:18:40Z`  
Status: **COMPLETE_FAIL_CLOSED**  
Release disposition: **BLOCKED_PENDING_APPROVALS**  
Training authorized: **NO**

## Release scope

- File count and total bytes: authoritative in the header of
  `CORRECTION_RELEASE_V2/SHA256_MANIFEST.txt`.
- The release SHA-256 manifest is generated last at
  `CORRECTION_RELEASE_V2/SHA256_MANIFEST.txt` and covers every file except itself
  and the final validator reports (self-referential verification artifacts).
- No GitHub push is authorized or performed.

## Reconciled corpus facts

| Fact | Value |
|---|---:|
| Promoted clean records | 6,973,883 |
| Promoted clean UTF-8 bytes | 44,592,208,994 |
| Logical licence-filtered records | 6,973,861 |
| Logical licence-filtered UTF-8 bytes | 44,591,876,066 |
| SCI-021 record exclusions still required | 22 rows / 332,928 B |
| Privacy-flagged records | 615,224 |
| Quarantine | 450,781 |
| Retain pending justification | 164,443 |
| Strong-eval reservations (union) | 7,257 |
| Training-eligible records | 0 |
| Training allowlist rows | 0 |
| MINK tokens | NOT_MEASURED |

## Validation

- Independent validator: **PASS** — 31 PASS,
  0 FAIL, 4 NOT_RUN.
- Finalizer: **BLOCKED_GATES_OPEN**; invariants passed: **True**;
  complete dataset decisions: **42/42**.
- Full-corpus integrity audit: **PASS** — 6,973,883 SHA-verified records,
  44,592,208,994 UTF-8 bytes, 0 malformed/missing/mismatch/duplicates,
  all 615,224 flagged and 6,903/7,257 benchmark hashes found.
- Privacy v4 regression: **23/23**; v4.1 integrity tests: **7/7**.
- Bounded match-limit sample: 910 records, max 170 matches, no 200-limit hit;
  full census **NOT_RUN**.

## Protected assets

| Asset | Evidence |
|---|---|
| Mission C closeout | 51/51 manifest entries verified; manifest SHA-256 `38ca7ae0ea7746695bdfbdb3664044127ed981d94831a1614b1686fdfa20b333` |
| Pre-correction workspace | 165/165 manifest entries verified; manifest SHA-256 `c865b97b30ce2281bed7925abdbe3667b9e45471c85256e5dafbb096f901a105` |
| Promoted clean corpus | 42/42 compressed files match promotion verification; `478604c35f03d2b6f3a5187d6521e308d31739d97ebb7e1cf4b562a030999a6e` |
| Raw corpus | 42 datasets / 8,100 files / 21,801,459,256 bytes, unchanged vs baseline |
| MINK repo | HEAD `08cdc8c...`; working tree status matches pre-mission baseline |
| Immutability audit | `e8de09a52d5e60faf2784cf2b9353d56d9c5b68131845684dbc72aaab009afcb` |

## Limitations (never reported as PASS)

1. **v4.1 full-corpus match-limit census — NOT_RUN.** Only the bounded sample exists.
2. **v4.1 full-corpus privacy scan — NOT_RUN.** v4.0 is the historical full scan.
3. **Redacted training corpus — NOT_RUN / does not exist.**
4. **Task-level eval carving and full decontamination — NOT_RUN / NOT_IMPLEMENTED.**
5. **All ten human approvals — PENDING (0/10).**

## Release verdict

The correction package is internally consistent, independently validated, and
fail-closed. It is **not** an approved training corpus. The training allowlist is
empty and token counts remain `NOT_MEASURED`.

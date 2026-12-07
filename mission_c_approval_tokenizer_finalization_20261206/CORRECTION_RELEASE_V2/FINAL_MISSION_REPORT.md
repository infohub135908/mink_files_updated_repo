# MINK Correction Mission — Final Report

Generated: `2026-12-07T12:18:40Z`  
Release: **CORRECTION_RELEASE_V2**  
Verdict: **COMPLETE_FAIL_CLOSED**  
Disposition: **BLOCKED_PENDING_APPROVALS**  
Training authorized: **NO**

## 1. Objective

Repair the corpus approval/privacy/evaluation/finalizer package without
re-downloading data, repeating global dedup, rebuilding a tokenizer from
arbitrary data, modifying MINK production architecture, or fabricating approvals.

## 2. Defects found and corrected

| Defect | Correction |
|---|---|
| Finalizer emitted one dataset plus a "truncated for brevity" placeholder | Finalizer V2 emits **42 complete decisions** and fail-closed invariants |
| Validator hard-coded mixed-filter `True`, checked only V3, under-validated privacy | Independent validator V2 re-derives filters, V4⊆V3, privacy, corpus, approvals, tokenizer, manifest |
| Eligible manifest had stale privacy status and 42 incomplete gates | Eligible corpus V2 has a 42-row gate matrix with explicit blocking reasons |
| Evaluation manifest mixed V3 7,257 with V4 | Manifest V2 reconciles 7,257 / 6,903 / 354 / union 7,257 |
| Privacy summary mislabeled per-rule class hits as unique records | Audit separates unique dominant classes (615,224) from per-rule class hits (708,992) |
| v4 silently truncated at 200 matches and did not measure malformed/missing-hash records | v4.1 adds integrity counters and a 10,000-match hard cap; 7 tests pass |
| SCI-021 filter not reflected in promoted clean | V2 documents 22 required hash exclusions and ships the exclusion list; clean data unchanged |
| LOCAL-001 retained size misstated as ~1.1 MB | Corrected to **670,471 UTF-8 bytes** |
| Approval packet evidence stale | Approval packet/register V2 systematically rewritten; all gates PENDING |
| Workspace SHA manifest stale | New release manifest generated over the corrected tree |

## 3. Reconciled evidence

- Promoted clean: **6,973,883 records / 44,592,208,994 UTF-8 bytes**.
- Logical licence-filtered: **6,973,861 / 44,591,876,066**.
- SCI-021: **212 retained / 379,911 bytes**; **22 excluded / 332,928 bytes**.
- Candidate accounting: **130 = 0 accepted + 46 excluded + 84 held**.
- Licence evidence: **109 rows / 37 sources**, all size+SHA verified; **5** acquired
  sources have no local licence file.
- Mixed-licence filters: **8/8** artifacts byte-identical to Mission C; leak tests pass.
- Privacy: **615,224** flagged (450,781 quarantine + 164,443 retain-pending);
  **6,903** strong-eval v4; **7,257** conservative union; **354** v3-only.
- Full integrity audit: **42/42 datasets PASS**, 0 malformed, 0 missing/mismatched
  SHA-256, 0 duplicate hashes; all flagged and benchmark hashes found.
- Tokenizer: 48,000-vocab model; 313,467,904 params (actual match);
  **no production tokenizer**; tokens **NOT_MEASURED**.

## 4. Verification

- Independent validator: **PASS** — 31 PASS,
  0 FAIL, 4 NOT_RUN.
- Finalizer V2 invariants: **PASS**; 42 decisions; 0 eligible records.
- v4 privacy fixtures: **23/23**.
- v4.1 integrity tests: **7/7**.
- Release manifest check: executed after manifest generation (see
  `SHA256_MANIFEST.txt`; validator reports are self-referential exclusions).

## 5. Preserved immutable assets

- Mission C closeout: **51/51** manifest entries verified, no modifications.
- Pre-correction workspace: **165/165** manifest entries verified; only additive
  `CORRECTION_RELEASE_V2/` content added.
- Promoted clean: **42/42** compressed files match promotion verification.
- Raw corpus: **42 datasets / 8,100 files / 21,801,459,256 bytes**, unchanged.
- MINK repo: HEAD `08cdc8cf...` unchanged; working-tree status matches the
  pre-mission baseline (pre-existing changes only).
- No destructive Git operation; **no push performed**.

## 6. Open gates (all PENDING)

A-01 permissive-source policy · A-02 LOCAL-001 GPL filter · A-03 LOW-006 SPDX
allowlist · A-04 SCI-021 filter/record exclusion · A-05 SCI-010 exclusion ·
A-06 privacy policy + v4.1 census · A-07 authoritative evaluation manifest ·
A-08 production tokenizer · A-09 residual risks · A-10 final acceptance.

## 7. Limitations (NOT_RUN, not PASS)

1. v4.1 full-corpus match-limit census — only a 910-record bounded sample exists.
2. v4.1 full-corpus privacy scan — v4.0 remains historical evidence.
3. Redacted training corpus — does not exist.
4. Task-level eval carving and complete decontamination — not implemented.
5. All human approvals — pending.

## 8. Verdict

The correction release is **complete, internally reconciled, independently
validated, and fail-closed**. It is **not** an approved training corpus. The
training allowlist is intentionally empty, no approval is inferred, and token
counts remain `NOT_MEASURED`.

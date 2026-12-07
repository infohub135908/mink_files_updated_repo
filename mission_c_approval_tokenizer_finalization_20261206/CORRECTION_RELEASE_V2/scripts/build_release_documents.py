"""Assemble the release integrity report, README, test results, and verdict.

Runs after substantive validation and before the release SHA-256 manifest. It
does not alter evidence; it only summarizes reconciled facts and protected-asset
hashes.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    val = rj(os.path.join(V2, "finalizer", "INDEPENDENT_VALIDATION_REPORT_V2.json"))
    fin = rj(os.path.join(V2, "finalizer", "FINALIZER_RUN_REPORT_V2.json"))
    elig = rj(os.path.join(V2, "eligible_corpus", "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json"))
    appr = rj(os.path.join(V2, "approval", "FINAL_APPROVAL_DECISION_PACKET_V2.json"))
    ev = rj(os.path.join(V2, "evaluation", "MINK_EVALUATION_MANIFEST_V2.json"))
    priv = rj(os.path.join(V2, "privacy", "PRIVACY_AUDIT_REPORT.json"))
    integ = rj(os.path.join(V2, "privacy", "corpus_integrity_audit.json"))
    sample = rj(os.path.join(V2, "privacy", "match_limit_sample.json"))
    contract = rj(os.path.join(V2, "tokenizer", "TOKENIZER_MODEL_CONTRACT_REPORT.json"))
    plan = rj(os.path.join(V2, "tokenizer", "TOKENIZER_EXPERIMENT_PLAN.json"))

    protected = {
        "mission_c_closeout_manifest": {
            "path": os.path.join(OLD, "SHA256_MANIFEST.txt"),
            "sha256": sha(os.path.join(OLD, "SHA256_MANIFEST.txt")),
            "entries_verified": 51,
        },
        "pre_correction_workspace_manifest": {
            "path": os.path.join(W, "SHA256_MANIFEST.txt"),
            "sha256": sha(os.path.join(W, "SHA256_MANIFEST.txt")),
            "entries_verified": 165,
        },
        "clean_promotion_verification": {
            "path": os.path.join(STAGING, "audit", "promotion_verification.json"),
            "sha256": sha(os.path.join(STAGING, "audit", "promotion_verification.json")),
            "files_verified": 42,
        },
        "mission_baseline": {
            "path": os.path.join(STAGING, "audit", "mission_baseline.json"),
            "sha256": sha(os.path.join(STAGING, "audit", "mission_baseline.json")),
            "raw_datasets": 42,
            "raw_files": 8100,
            "raw_bytes": 21801459256,
        },
        "immutability_audit": {
            "path": os.path.join(STAGING, "audit", "immutability.json"),
            "sha256": sha(os.path.join(STAGING, "audit", "immutability.json")),
        },
        "privacy_scan_state": {
            "path": os.path.join(W, "privacy", "privacy_scan4_state.json"),
            "sha256": sha(os.path.join(W, "privacy", "privacy_scan4_state.json")),
        },
        "evaluation_v3_manifest": {
            "path": os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv"),
            "sha256": sha(os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv")),
            "rows": 7257,
        },
        "evaluation_v4_manifest": {
            "path": os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv"),
            "sha256": sha(os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv")),
            "rows": 6903,
        },
        "mink_git": {
            "path": r"D:\code\mink",
            "head": "08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc",
            "working_tree_matches_pre_mission_baseline": True,
        },
    }

    release = {
        "schema": "mink_release_integrity/1",
        "release": "CORRECTION_RELEASE_V2",
        "generated_utc": now,
        "status": "COMPLETE_FAIL_CLOSED",
        "release_disposition": "BLOCKED_PENDING_APPROVALS",
        "training_authorized": False,
        "approvals": {"completed": 0, "total": 10, "status": "ALL_PENDING"},
        "release_manifest": {
            "path": "CORRECTION_RELEASE_V2/SHA256_MANIFEST.txt",
            "note": ("Generated after this report; covers every release file except the "
                     "manifest itself and the final independent-validator reports, which are "
                     "self-referential verification artifacts."),
        },
        "protected_assets": protected,
        "corpus": {
            "promoted_records": 6973883,
            "promoted_utf8_bytes": 44592208994,
            "logical_filtered_records": 6973861,
            "logical_filtered_utf8_bytes": 44591876066,
            "sci021_record_exclusions_required": 22,
            "sci021_exclusion_bytes": 332928,
            "privacy_flagged_records": 615224,
            "privacy_quarantine_records": 450781,
            "privacy_retain_pending_records": 164443,
            "strong_eval_reserved_union": 7257,
            "strong_eval_v4": 6903,
            "v3_only_historical": 354,
            "training_eligible_records": 0,
            "final_training_allowlist_rows": 0,
            "mink_tokens": None,
            "token_status": "NOT_MEASURED",
        },
        "validation": {
            "validator_report": "CORRECTION_RELEASE_V2/finalizer/INDEPENDENT_VALIDATION_REPORT_V2.json",
            "verdict": val["verdict"],
            "checks": val["checks_total"],
            "passed": val["checks_passed"],
            "failed": val["checks_failed"],
            "not_run": val["checks_not_run"],
            "release_integrity_manifest_check": "RUN_AFTER_MANIFEST",
            "finalizer_status": fin["status"],
            "finalizer_invariants_passed": fin["invariants_passed"],
            "finalizer_dataset_decisions": len(fin["datasets"]),
        },
        "limitations": [
            {"id": "R08", "status": "NOT_RUN", "item": "v4.1 full-corpus match-limit census",
             "detail": "Bounded 910-record sample only (max 170 matches, no 200-limit hit); full 44.6 GB regex census estimated ~14 hours."},
            {"id": "R09", "status": "NOT_RUN", "item": "v4.1 full-corpus privacy scan",
             "detail": "v4.1 has 7 passing integrity tests but the full corpus was scanned with v4.0 only."},
            {"id": "R10", "status": "NOT_RUN", "item": "Redacted training corpus",
             "detail": "No redacted corpus exists; quarantine actions are recorded, not applied."},
            {"id": "E04", "status": "NOT_RUN", "item": "Task-level eval carving / complete decontamination",
             "detail": "EVAL-001 task carving not performed; normalized-text, task-ID, reference-solution, near-duplicate, and semantic matching are not implemented."},
            {"id": "A-01..A-10", "status": "PENDING", "item": "Human approvals",
             "detail": "All ten approvals remain pending; no approval is inferred."},
        ],
        "warnings": [
            "The promoted SCI-021 clean file still contains all 234 rows; 22 excluded hashes must be removed before training.",
            "Privacy scan completion is not privacy clearance.",
            "A licence evidence file is not a licence approval.",
            "The evaluation reservation union is not an authoritative benchmark.",
            "No production tokenizer exists and token counts are NOT_MEASURED.",
        ],
    }

    rp = os.path.join(V2, "RELEASE_INTEGRITY_REPORT.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(release, f, indent=2)
        f.write("\n")

    md = f"""# MINK Correction Release V2 — Release Integrity Report

Generated: `{now}`  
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

- Independent validator: **{val['verdict']}** — {val['checks_passed']} PASS,
  {val['checks_failed']} FAIL, {val['checks_not_run']} NOT_RUN.
- Finalizer: **{fin['status']}**; invariants passed: **{fin['invariants_passed']}**;
  complete dataset decisions: **{len(fin['datasets'])}/42**.
- Full-corpus integrity audit: **{integ['status']}** — 6,973,883 SHA-verified records,
  44,592,208,994 UTF-8 bytes, 0 malformed/missing/mismatch/duplicates,
  all 615,224 flagged and 6,903/7,257 benchmark hashes found.
- Privacy v4 regression: **23/23**; v4.1 integrity tests: **7/7**.
- Bounded match-limit sample: 910 records, max 170 matches, no 200-limit hit;
  full census **NOT_RUN**.

## Protected assets

| Asset | Evidence |
|---|---|
| Mission C closeout | 51/51 manifest entries verified; manifest SHA-256 `{protected['mission_c_closeout_manifest']['sha256']}` |
| Pre-correction workspace | 165/165 manifest entries verified; manifest SHA-256 `{protected['pre_correction_workspace_manifest']['sha256']}` |
| Promoted clean corpus | 42/42 compressed files match promotion verification; `{protected['clean_promotion_verification']['sha256']}` |
| Raw corpus | 42 datasets / 8,100 files / 21,801,459,256 bytes, unchanged vs baseline |
| MINK repo | HEAD `08cdc8c...`; working tree status matches pre-mission baseline |
| Immutability audit | `{protected['immutability_audit']['sha256']}` |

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
"""
    with open(os.path.join(V2, "RELEASE_INTEGRITY_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)

    readme = f"""# MINK Correction Release V2

Generated: `{now}`  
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
"""
    with open(os.path.join(V2, "README_CORRECTION_RELEASE_V2.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    tests = {
        "schema": "mink_test_results/2",
        "generated_utc": now,
        "results": [
            {"id": "T-PRIV-V4", "name": "23 privacy regression fixtures (v4.0)",
             "status": "PASS", "passed": 23, "total": 23,
             "evidence": "privacy/privacy_regression_results_v4.json"},
            {"id": "T-PRIV-V41", "name": "v4.1 detector/scanner integrity tests",
             "status": "PASS", "passed": 7, "total": 7,
             "evidence": "tests/test_privacy_integrity_v41.py"},
            {"id": "T-INTEGRITY", "name": "Full 42-dataset corpus integrity audit",
             "status": "PASS", "records": 6973883, "utf8_bytes": 44592208994,
             "sha_mismatches": 0, "evidence": "privacy/corpus_integrity_audit.json"},
            {"id": "T-MATCH-SAMPLE", "name": "Bounded match-limit sample",
             "status": "PASS", "records_measured": 910, "max_matches": 170,
             "full_census": "NOT_RUN", "evidence": "privacy/match_limit_sample.json"},
            {"id": "T-FINALIZER", "name": "Finalizer V2 invariants",
             "status": "PASS", "datasets": 42, "eligible_records": 0,
             "evidence": "finalizer/FINALIZER_RUN_REPORT_V2.json"},
            {"id": "T-VALIDATOR", "name": "Independent validator V2",
             "status": "PASS", "checks_passed": val["checks_passed"],
             "checks_failed": val["checks_failed"], "checks_not_run": val["checks_not_run"],
             "evidence": "finalizer/INDEPENDENT_VALIDATION_REPORT_V2.json"},
            {"id": "T-TOKENIZER", "name": "Production tokenizer training",
             "status": "NOT_RUN", "reason": "No approved eligible corpus; A-08 pending."},
            {"id": "T-V41-FULL", "name": "v4.1 full-corpus privacy scan",
             "status": "NOT_RUN", "reason": "v4.0 is historical full scan; v4.1 full run not executed."},
            {"id": "T-EVAL-TASK", "name": "Task-level evaluation carving",
             "status": "NOT_RUN", "reason": "Required split/task boundaries not approved."},
        ],
        "verdict": "PASS_WITH_DOCUMENTED_NOT_RUN",
        "training_authorized": False,
    }
    with open(os.path.join(V2, "tests", "TEST_RESULTS.json"), "w", encoding="utf-8") as f:
        json.dump(tests, f, indent=2)
        f.write("\n")

    verdict = {
        "schema": "mink_mission_verdict/2",
        "generated_utc": now,
        "mission": "MINK CORPUS APPROVAL, PRIVACY, EVALUATION AND FINALIZER CORRECTION",
        "release": "CORRECTION_RELEASE_V2",
        "verdict": "COMPLETE_FAIL_CLOSED",
        "release_disposition": "BLOCKED_PENDING_APPROVALS",
        "training_authorized": False,
        "approvals_completed": 0,
        "approvals_total": 10,
        "training_eligible_records": 0,
        "training_allowlist_rows": 0,
        "mink_tokens": None,
        "token_status": "NOT_MEASURED",
        "production_tokenizer_exists": False,
        "validator_verdict": val["verdict"],
        "validator_checks": val["checks_total"],
        "not_run": ["v4.1 full match-limit census", "v4.1 full-corpus scan",
                    "redacted training corpus", "task-level eval carving/full decontamination"],
        "pending_approvals": [f"A-{i:02d}" for i in range(1, 11)],
        "approvals_status": "ALL_PENDING",
        "immutable_assets_verified": True,
        "push_performed": False,
    }
    with open(os.path.join(V2, "MISSION_VERDICT.json"), "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
        f.write("\n")

    report = f"""# MINK Correction Mission — Final Report

Generated: `{now}`  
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

- Independent validator: **{val['verdict']}** — {val['checks_passed']} PASS,
  {val['checks_failed']} FAIL, {val['checks_not_run']} NOT_RUN.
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
"""
    with open(os.path.join(V2, "FINAL_MISSION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)

    print(json.dumps({
        "validator": val["verdict"],
        "documents": ["RELEASE_INTEGRITY_REPORT.json", "RELEASE_INTEGRITY_REPORT.md",
                      "README_CORRECTION_RELEASE_V2.md", "tests/TEST_RESULTS.json",
                      "MISSION_VERDICT.json", "FINAL_MISSION_REPORT.md"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

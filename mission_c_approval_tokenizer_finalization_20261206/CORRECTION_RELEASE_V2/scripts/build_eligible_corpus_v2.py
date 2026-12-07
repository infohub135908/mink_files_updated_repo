"""Build the corrected 42-dataset eligible-corpus manifest (V2).

Every gate is fail-closed:
  * licence: all 42 acquired datasets remain in legal review (A-01..A-05 pending);
  * privacy: v4.0 scan complete, but policy approval A-06 pending and the v4.1
    full match-limit census is NOT_RUN;
  * benchmark: 7,257-record conservative reservation union, A-07 pending;
  * tokenizer: no production tokenizer exists, A-08 pending;
  * final acceptance: A-10 pending.

The promoted clean corpus is NOT a training corpus. It contains all 234 SCI-021
records, of which 22 must be excluded by record hash before training. The final
training allowlist is empty.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "eligible_corpus")
LIC = os.path.join(W, "licensing")
APP = os.path.join(W, "approval")
PRIV = os.path.join(W, "privacy")
EVAL = os.path.join(V2, "evaluation")
CQA_PATH = r"D:\mink_mission_staging\audit\content_quality_audit.json"
UNION = os.path.join(EVAL, "EVALUATION_RESERVATION_UNION.csv")
SCI_MANIFEST = os.path.join(LIC, "staging", "SCI-021.component_manifest.csv")

EXPECTED = {
    "recovered_records": 6973883,
    "recovered_bytes": 44592208994,
    "filtered_records": 6973861,
    "filtered_bytes": 44591876066,
    "flagged_records": 615224,
    "quarantine": 450781,
    "retain_pending": 164443,
    "strong_union": 7257,
    "strong_v4": 6903,
    "v3_only": 354,
}
POST_FILTER_OVERRIDES = {
    # Promoted SCI-021 clean still contains all 234 records; 22 are excluded by
    # the approved-when-signed filter manifest. Training must exclude them first.
    "MINK-SCI-021": {
        "records": 212,
        "utf8_bytes": 379911,
        "promoted_clean_records": 234,
        "promoted_clean_bytes": 712839,
        "record_exclusion_required": 22,
        "record_exclusion_bytes": 332928,
        "note": ("Promoted clean file is unfiltered (234 rows). A-04 requires excluding "
                 "20 noncommercial rows + 1 licence text + 1 unmapped row by hash."),
    },
    "MINK-LOCAL-001": {
        "records": 8,
        "utf8_bytes": 670471,
        "promoted_clean_records": 8,
        "promoted_clean_bytes": 670471,
        "record_exclusion_required": 0,
        "record_exclusion_bytes": 0,
        "note": "Promoted clean already contains only the 8 permissive components.",
    },
    "MINK-LOW-006": {
        "records": 4517,
        "utf8_bytes": 36116924,
        "promoted_clean_records": 4517,
        "promoted_clean_bytes": 36116924,
        "record_exclusion_required": 0,
        "record_exclusion_bytes": 0,
        "note": "Promoted clean already contains only the 4,517 allowlisted rows.",
    },
}


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    cqa = json.load(open(CQA_PATH, encoding="utf-8"))
    prov = {r["record_id"]: r for r in load_csv(os.path.join(LIC, "SOURCE_PROVENANCE_FINAL.csv"))
            if r["acquisition_status"] == "ACQUIRED"}
    lic = {r["record_id"]: r for r in load_csv(os.path.join(LIC, "SOURCE_LICENSE_FINAL.csv"))}
    cand = {r["record_id"]: r for r in load_csv(os.path.join(APP, "CANDIDATE_DISPOSITION_FINAL.csv"))}
    scan = json.load(open(os.path.join(PRIV, "privacy_scan4_state.json"), encoding="utf-8"))
    ev = json.load(open(os.path.join(EVAL, "MINK_EVALUATION_MANIFEST_V2.json"), encoding="utf-8"))
    strong_v4 = {k: int(v) for k, v in ev["corpus"]["strong_eval_by_dataset_v4"].items()}
    strong_union = {k: int(v) for k, v in ev["corpus"]["strong_eval_by_dataset_union"].items()}
    strong_v3 = {k: int(v) for k, v in ev["corpus"]["strong_eval_by_dataset_v3"].items()}
    union_rows = load_csv(UNION)
    union_by_ds = Counter(r["record_id"] for r in union_rows)

    if len(prov) != 42 or len(cqa["datasets"]) != 42:
        raise SystemExit(f"dataset count mismatch: provenance={len(prov)} cqa={len(cqa['datasets'])}")
    if set(prov) != set(cqa["datasets"]):
        raise SystemExit("provenance and CQA dataset ids differ")
    if sum(strong_v4.values()) != EXPECTED["strong_v4"]:
        raise SystemExit("v4 strong total mismatch")
    if sum(strong_union.values()) != EXPECTED["strong_union"] or len(union_rows) != EXPECTED["strong_union"]:
        raise SystemExit("union total mismatch")
    if sum(union_by_ds.values()) != EXPECTED["strong_union"]:
        raise SystemExit("union CSV total mismatch")

    # SCI-021 excluded rows: hash-only artifact for record-level exclusion.
    sci_excluded = [r for r in load_csv(SCI_MANIFEST) if r["action"].startswith("EXCLUDE_")]
    if len(sci_excluded) != 22:
        raise SystemExit(f"SCI-021 excluded rows {len(sci_excluded)} != 22")
    excl_path = os.path.join(OUT, "SCI_021_EXCLUDED_RECORD_HASHES.csv")
    with open(excl_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset_id", "original_sha256", "license_category", "action", "reason"])
        for r in sci_excluded:
            w.writerow(["MINK-SCI-021", r["original_sha256"], r["license_category"],
                        r["action"], r["reason"]])

    rows = []
    total_filtered_records = 0
    total_filtered_bytes = 0
    total_promoted_records = 0
    total_promoted_bytes = 0
    total_flagged = 0
    total_quarantine = 0
    total_retain_pending = 0
    total_strong_reserved = 0
    total_exclusion_records = 0
    total_exclusion_bytes = 0

    for ds in sorted(cqa["datasets"]):
        meta = cqa["datasets"][ds]
        p = prov[ds]
        l = lic[ds]
        c = cand[ds]
        s = scan["completed"][ds]
        promoted_records = int(meta["records"])
        promoted_bytes = int(meta["text_bytes"])
        override = POST_FILTER_OVERRIDES.get(ds)
        if override:
            f_records = override["records"]
            f_bytes = override["utf8_bytes"]
        else:
            f_records = promoted_records
            f_bytes = promoted_bytes

        flagged = int(s["flagged_records"])
        q = int(s.get("action_counts", {}).get("QUARANTINE_RECORD", 0))
        rp = int(s.get("action_counts", {}).get("RETAIN_PENDING_JUSTIFICATION", 0))
        total_promoted_records += promoted_records
        total_promoted_bytes += promoted_bytes
        total_filtered_records += f_records
        total_filtered_bytes += f_bytes
        total_flagged += flagged
        total_quarantine += q
        total_retain_pending += rp
        total_strong_reserved += union_by_ds.get(ds, 0)

        exclusion_records = override["record_exclusion_required"] if override else 0
        exclusion_bytes = override["record_exclusion_bytes"] if override else 0
        total_exclusion_records += exclusion_records
        total_exclusion_bytes += exclusion_bytes
        if p["records"] and int(p["records"]) != promoted_records:
            raise SystemExit(f"{ds} provenance records != CQA records")

        license_status = l["final_license_status"]
        if license_status not in ("LEGAL_REVIEW_REQUIRED", "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL",
                                  "UNSUPPORTED_FORMAT"):
            raise SystemExit(f"{ds} unexpected acquired licence status {license_status}")
        if license_status == "UNSUPPORTED_FORMAT":
            filter_status = "UNSUPPORTED_FORMAT_NO_CORPUS"
        elif license_status == "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL":
            filter_status = "FILTER_APPLIED_PENDING_APPROVAL"
        else:
            filter_status = "NO_SOURCE_FILTER_REQUIRED"
        if ds == "MINK-SCI-021":
            filter_status = "FILTER_MANIFEST_READY_PROMOTED_CLEAN_UNFILTERED"

        blocking = [
            "LICENSE_PENDING_A01_A05",
            "PRIVACY_PENDING_A06",
            "BENCHMARK_PENDING_A07",
            "TOKENIZER_MISSING_A08",
            "FINAL_ACCEPTANCE_PENDING_A09_A10",
        ]
        if ds in POST_FILTER_OVERRIDES:
            blocking.insert(0, "FILTER_APPROVAL_PENDING")
        if ds == "MINK-SCI-021":
            blocking.insert(0, "PROMOTED_CLEAN_CONTAINS_22_EXCLUDED_ROWS")
        if license_status == "UNSUPPORTED_FORMAT":
            blocking.insert(0, "UNSUPPORTED_FORMAT_NO_EXTRACTABLE_RECORDS")

        row = {
            "dataset_id": ds,
            "dataset_name": p["dataset_name"],
            "source_family_id": p["source_family_id"],
            "promoted_clean_file": p["promoted_clean_file"],
            "promoted_clean_records": promoted_records,
            "promoted_clean_utf8_bytes": promoted_bytes,
            "post_license_filter_records": f_records,
            "post_license_filter_utf8_bytes": f_bytes,
            "record_exclusions_required_before_training": exclusion_records,
            "record_exclusion_bytes": exclusion_bytes,
            "license_gate": "PENDING_A01_A05",
            "license_status": license_status,
            "license_name": l["license_name"],
            "license_expression": l["license_expression"],
            "local_evidence_status": l["local_evidence_status"],
            "required_license_action": l["required_action"],
            "filter_gate": filter_status,
            "privacy_gate": "PENDING_A06",
            "privacy_scan_status": "V4_FULL_SCAN_COMPLETE",
            "privacy_flagged_records": flagged,
            "privacy_quarantine_records": q,
            "privacy_retain_pending_justification_records": rp,
            "privacy_cleared": False,
            "benchmark_gate": "PENDING_A07",
            "strong_eval_reserved_v3": strong_v3.get(ds, 0),
            "strong_eval_reserved_v4": strong_v4.get(ds, 0),
            "strong_eval_reserved_union": strong_union.get(ds, 0),
            "benchmark_reservation_scope": ("DATASET_LEVEL_UNTIL_SPLIT_AND_TASK_BOUNDARY_APPROVED"
                                            if strong_union.get(ds, 0) else "NO_STRONG_RESERVATION_DETECTED"),
            "tokenizer_gate": "PENDING_A08",
            "production_tokenizer_exists": False,
            "final_acceptance_gate": "PENDING_A10",
            "candidate_status": c["final_candidate_status"],
            "candidate_status_group": c["final_status_group"],
            "training_eligible_records": 0,
            "training_eligible_bytes": 0,
            "included_in_training": False,
            "blocking_reasons": blocking,
        }
        rows.append(row)

    if (total_promoted_records != EXPECTED["recovered_records"]
            or total_promoted_bytes != EXPECTED["recovered_bytes"]):
        raise SystemExit(f"promoted totals mismatch {total_promoted_records}/{total_promoted_bytes}")
    # Promoted clean for SCI-021 is unfiltered; logical post-filter totals subtract 22 rows.
    # Rebuild logical totals from post-filter values (CQA already excludes LOCAL/LOW exclusions).
    logical_records = EXPECTED["recovered_records"] - total_exclusion_records
    logical_bytes = EXPECTED["recovered_bytes"] - total_exclusion_bytes
    if total_exclusion_records != 22 or total_exclusion_bytes != 332928:
        raise SystemExit(f"exclusion totals mismatch {total_exclusion_records}/{total_exclusion_bytes}")
    if logical_records != EXPECTED["filtered_records"] or logical_bytes != EXPECTED["filtered_bytes"]:
        raise SystemExit(f"filtered totals mismatch {logical_records}/{logical_bytes}")
    if total_filtered_records != logical_records or total_filtered_bytes != logical_bytes:
        raise SystemExit(f"per-dataset filtered totals mismatch {total_filtered_records}/{total_filtered_bytes}")
    if total_flagged != EXPECTED["flagged_records"] or total_quarantine != EXPECTED["quarantine"]:
        raise SystemExit(f"privacy totals mismatch {total_flagged}/{total_quarantine}")
    if total_retain_pending != EXPECTED["retain_pending"]:
        raise SystemExit("retain-pending total mismatch")
    if total_strong_reserved != EXPECTED["strong_union"]:
        raise SystemExit("strong union per-dataset total mismatch")

    manifest = {
        "schema": "mink_final_eligible_corpus_manifest/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "BLOCKED_NO_ELIGIBLE_CORPUS",
        "training_ready": False,
        "policy": ("A record is tokenizer/training eligible only after approved licence, "
                   "cleared privacy, approved benchmark exclusion, frozen production tokenizer, "
                   "and final acceptance. Every gate is pending, so zero records are eligible."),
        "stages": {
            "promoted_clean_corpus": {
                "datasets": 42,
                "non_empty_datasets": 41,
                "unsupported_datasets": 1,
                "records": total_promoted_records,
                "utf8_bytes": total_promoted_bytes,
                "status": "VERIFIED_RECOVERY_ARTIFACT_NOT_TRAINING_CORPUS",
            },
            "license_filtered_logical": {
                "datasets": 41,
                "records": logical_records,
                "utf8_bytes": logical_bytes,
                "excluded_records": total_exclusion_records,
                "excluded_bytes": total_exclusion_bytes,
                "status": "FILTERS_READY_PENDING_HUMAN_APPROVAL",
                "note": ("LOCAL-001 and LOW-006 promoted clean files are already filtered. "
                         "SCI-021 promoted clean still contains the 22 excluded rows; they must "
                         "be removed by hash (SCI_021_EXCLUDED_RECORD_HASHES.csv) before training."),
            },
            "privacy_scanned": {
                "datasets": 42,
                "records": total_promoted_records,
                "flagged_records": total_flagged,
                "quarantined_records": total_quarantine,
                "retain_pending_justification_records": total_retain_pending,
                "status": "SCAN_COMPLETE_POLICY_APPROVAL_PENDING_A06",
                "privacy_cleared": False,
                "v4_match_limit_census": "NOT_RUN",
            },
            "benchmark_reserved": {
                "datasets_with_reservations": sum(1 for r in rows if r["strong_eval_reserved_union"] > 0),
                "strong_eval_reserved_union": total_strong_reserved,
                "strong_eval_reserved_v4": EXPECTED["strong_v4"],
                "v3_only_historical_reservations": EXPECTED["v3_only"],
                "status": "RESERVATION_HELD_PENDING_A07",
                "benchmark_cleared": False,
            },
            "tokenizer_training_allowlist": {
                "datasets": 0,
                "records": 0,
                "utf8_bytes": 0,
                "status": "EMPTY_NO_APPROVED_CLEARED_DATA",
            },
            "final_training_allowlist": {
                "datasets": 0,
                "records": 0,
                "utf8_bytes": 0,
                "mink_tokens": None,
                "token_status": "NOT_MEASURED",
                "status": "EMPTY_BLOCKED",
            },
        },
        "accepted_datasets": 0,
        "candidate_accounting": {
            "candidates": 130,
            "accepted": 0,
            "excluded_from_corpus": 46,
            "held": 84,
            "arithmetic": "0 + 46 + 84 = 130",
            "reconciles": True,
        },
        "per_dataset": rows,
        "artifacts": {
            "gate_matrix_csv": "CORRECTION_RELEASE_V2/eligible_corpus/DATASET_GATE_MATRIX.csv",
            "training_allowlist_csv": "CORRECTION_RELEASE_V2/eligible_corpus/FINAL_TRAINING_ALLOWLIST.csv",
            "sci_021_exclusion_hashes": {
                "path": "CORRECTION_RELEASE_V2/eligible_corpus/SCI_021_EXCLUDED_RECORD_HASHES.csv",
                "rows": len(sci_excluded),
                "sha256": sha256_file(excl_path),
            },
            "license_reconciliation": "CORRECTION_RELEASE_V2/licensing/LICENSING_RECONCILIATION.json",
            "privacy_audit": "CORRECTION_RELEASE_V2/privacy/PRIVACY_AUDIT_REPORT.json",
            "evaluation_manifest": "CORRECTION_RELEASE_V2/evaluation/MINK_EVALUATION_MANIFEST_V2.json",
        },
        "notes": [
            "All ten approvals A-01..A-10 remain PENDING.",
            "Privacy scan completion is not privacy clearance.",
            "Licence evidence collection is not licence approval.",
            "The provisional evaluation reservation is not an approved benchmark.",
            "No production tokenizer exists; token counts are NOT_MEASURED.",
            "The training allowlist is intentionally empty.",
        ],
    }

    matrix_path = os.path.join(OUT, "DATASET_GATE_MATRIX.csv")
    with open(matrix_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    allow_path = os.path.join(OUT, "FINAL_TRAINING_ALLOWLIST.csv")
    with open(allow_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset_id", "records", "utf8_bytes", "mink_tokens", "approval_basis"])
    manifest["artifacts"]["gate_matrix_csv_sha256"] = sha256_file(matrix_path)
    manifest["artifacts"]["training_allowlist_sha256"] = sha256_file(allow_path)

    manifest_path = os.path.join(OUT, "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    readme = f"""# MINK Eligible Corpus Manifest V2 (Correction Release)

Generated: `{manifest['generated_utc']}`  
Status: **{manifest['status']}** — training ready: **NO**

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

- Promoted clean corpus: **{total_promoted_records:,} records / {total_promoted_bytes:,} UTF-8 bytes**.
- Logical post-licence-filter corpus: **{logical_records:,} records / {logical_bytes:,} UTF-8 bytes**.
- Record exclusions still required before training: **{total_exclusion_records} SCI-021 rows /
  {total_exclusion_bytes:,} bytes**.
- Privacy flags (over promoted clean): **{total_flagged:,}** —
  {total_quarantine:,} quarantine + {total_retain_pending:,} retain-pending-justification.
- Strong-evaluation reservations: **{total_strong_reserved:,}** across
  {sum(1 for r in rows if r['strong_eval_reserved_union'] > 0)} datasets.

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
"""
    with open(os.path.join(OUT, "ELIGIBLE_CORPUS_README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(json.dumps({
        "datasets": len(rows),
        "promoted_records": total_promoted_records,
        "promoted_bytes": total_promoted_bytes,
        "logical_filtered_records": logical_records,
        "logical_filtered_bytes": logical_bytes,
        "sci021_exclusions": total_exclusion_records,
        "flagged": total_flagged,
        "strong_eval_reserved": total_strong_reserved,
        "allowlist_rows": 0,
        "status": manifest["status"],
        "manifest": manifest_path,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

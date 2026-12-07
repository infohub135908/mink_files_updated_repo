"""Build eligible-corpus stage manifests and reconciliation.

Eligibility requires approved licensing, privacy, benchmark and tokenizer gates.
No approval exists, so the final allowlist is zero by construction. All stage
counts are computed from verified evidence and keep distinct stages separate.
"""
from __future__ import annotations

import csv
import json
import os

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
FILTERED = {"MINK-LOCAL-001", "MINK-LOW-006", "MINK-SCI-021"}


def main():
    cqa = json.load(open(os.path.join(STAGING, "audit", "content_quality_audit.json"), encoding="utf-8"))
    total_rec = cqa["totals"]["records"]
    total_bytes = cqa["totals"]["text_bytes"]
    ds = cqa["datasets"]
    fs = json.load(open(os.path.join(W, "licensing", "audit", "source_filters_summary.json"), encoding="utf-8"))
    lic = json.load(open(os.path.join(W, "licensing", "LICENSING_FINAL_SUMMARY.json"), encoding="utf-8"))

    sci_exc_rec = fs["sci_021"]["excluded_noncommercial"] + fs["sci_021"]["excluded_license_text"] + fs["sci_021"]["excluded_unmapped"]
    sci_exc_bytes = 1206 + 330274 + 1448

    # Privacy scan progress (full contextual, checkpointed)
    scan_path = os.path.join(W, "privacy", "privacy_scan4_state.json")
    scan = json.load(open(scan_path, encoding="utf-8")) if os.path.exists(scan_path) else {"completed": {}}
    scan_records = sum(v["records"] for v in scan["completed"].values())
    scan_flagged = sum(v["flagged_records"] for v in scan["completed"].values())
    scan_strong = sum(v["strong_eval_records"] for v in scan["completed"].values())
    scan_datasets = len(scan["completed"])

    # Benchmark hold-list (full-corpus census, complete from v3)
    state3 = json.load(open(os.path.join(OLD, "audit", "privacy_benchmark_scan3_state.json"), encoding="utf-8"))
    strong_hold = sum(v["strong_eval_records"] for v in state3["completed"].values())

    license_records = total_rec - sci_exc_rec
    license_bytes = total_bytes - sci_exc_bytes

    # Per-dataset license-stage table
    per = []
    for rid in sorted(ds):
        d = ds[rid]
        if rid == "MINK-SCI-021":
            rec = d["records"] - sci_exc_rec
            byt = d["text_bytes"] - sci_exc_bytes
            note = "22 noncommercial/licence/unmapped records excluded."
        elif rid == "MINK-SCI-010":
            rec, byt, note = 0, 0, "Unsupported biological sequence; 0 records."
        else:
            rec, byt = d["records"], d["text_bytes"]
            note = "No source-level licence exclusion required."
        per.append({"dataset_id": rid, "recovered_records": d["records"],
                    "recovered_bytes": d["text_bytes"], "license_filtered_records": rec,
                    "license_filtered_bytes": byt, "note": note})

    manifest = {
        "schema": "mink_final_eligible_corpus_manifest/1",
        "status": "BLOCKED_NO_ELIGIBLE_CORPUS",
        "training_ready": False,
        "generated_utc": "2026-12-06T00:00:00Z",
        "gate_policy": ("A record is tokenizer/training eligible only with approved licence, "
                        "cleared privacy, cleared benchmark status, and a frozen production tokenizer. "
                        "None of these gates is approved, so no record is eligible."),
        "stages": {
            "recovered_global_dedup": {
                "datasets": 42, "records": total_rec, "utf8_bytes": total_bytes,
                "status": "VERIFIED_RECOVERY_ARTIFACT_NOT_APPROVED_TRAINING_CORPUS"},
            "license_filtered": {
                "datasets": 41, "records": license_records, "utf8_bytes": license_bytes,
                "excluded_records": sci_exc_rec, "excluded_bytes": sci_exc_bytes,
                "excluded_datasets": 1, "status": "FILTERS_APPLIED_PENDING_HUMAN_APPROVAL"},
            "privacy_cleared": {
                "datasets": 0, "records": 0, "utf8_bytes": 0,
                "contextual_scan_datasets_completed": scan_datasets,
                "contextual_scan_records_completed": scan_records,
                "contextual_scan_flagged": scan_flagged,
                "status": "PENDING_POLICY_APPROVAL_AND_FULL_SCAN_COMPLETION"},
            "benchmark_cleared": {
                "datasets": 0, "records": 0, "utf8_bytes": 0,
                "strong_eval_records_held": strong_hold,
                "status": "PENDING_AUTHORITATIVE_EVAL_MANIFEST"},
            "tokenizer_training_allowlist": {
                "datasets": 0, "records": 0, "utf8_bytes": 0,
                "status": "EMPTY_NO_APPROVED_PRIVACY_BENCHMARK_CLEARED_DATA"},
            "final_training_allowlist": {
                "datasets": 0, "records": 0, "utf8_bytes": 0, "mink_tokens": None,
                "token_status": "NOT_MEASURED", "status": "EMPTY_BLOCKED"},
        },
        "accepted_datasets": 0,
        "candidate_accounting": {
            "candidates": lic["candidates"], "accepted": lic["accepted"],
            "excluded_from_corpus": lic["excluded_from_corpus"], "held": lic["held"],
            "reconciles_130": lic["accepted"] + lic["excluded_from_corpus"] + lic["held"] == 130,
        },
        "per_dataset_license_stage": per,
    }
    os.makedirs(os.path.join(W, "eligible_corpus"), exist_ok=True)
    with open(os.path.join(W, "eligible_corpus", "FINAL_ELIGIBLE_CORPUS_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    # Scalable record manifest: header only (zero eligible records).
    fields = ["record_id", "dataset_id", "original_sha256", "license_status",
              "privacy_status", "benchmark_status", "eligibility_status", "reason"]
    with open(os.path.join(W, "eligible_corpus", "FINAL_ELIGIBLE_RECORDS.csv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(fields)

    rec = {
        "schema": "mink_corpus_reconciliation/1",
        "candidate_total": lic["candidates"],
        "accepted": lic["accepted"],
        "excluded_from_corpus": lic["excluded_from_corpus"],
        "held": lic["held"],
        "arithmetic": f"{lic['accepted']} + {lic['excluded_from_corpus']} + {lic['held']} = {lic['accepted']+lic['excluded_from_corpus']+lic['held']}",
        "reconciled": lic["accepted"] + lic["excluded_from_corpus"] + lic["held"] == 130,
        "acquired_datasets": 42, "non_empty_datasets": 41, "unsupported_datasets": 1,
        "recovered_records": total_rec, "recovered_bytes": total_bytes,
        "license_filtered_records": license_records, "license_filtered_bytes": license_bytes,
        "final_eligible_records": 0, "final_eligible_bytes": 0,
        "final_mink_tokens": None, "final_token_status": "NOT_MEASURED",
        "strong_eval_held": strong_hold,
    }
    with open(os.path.join(W, "eligible_corpus", "CORPUS_RECONCILIATION.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()

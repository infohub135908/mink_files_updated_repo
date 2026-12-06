"""Build an evidence-backed disposition for all 130 source candidates.

This does not upgrade any candidate to accepted. It separates:
  * source-level disposition,
  * whether the source was actually acquired,
  * dataset-level pipeline disposition,
  * remaining mandatory gates.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
MASTER = r"D:\code\mink\MINK_MASTER_DATASET_SELECTION.csv"
OUT_CSV = os.path.join(ROOT, "deliverables", "CANDIDATE_DISPOSITION_RECONCILIATION.csv")
OUT_JSON = os.path.join(ROOT, "audit", "candidate_disposition_reconciliation.json")

EVAL_IDS = {"MINK-AG-016", "MINK-AG-021", "MINK-AG-025", "MINK-AG-026",
            "MINK-AG-027", "MINK-SCI-017", "MINK-SCI-019"}
NAMED_BENCHMARK_RISK = {"MINK-AG-001", "MINK-AG-002", "MINK-AG-003", "MINK-AG-005",
                        "MINK-AG-011", "MINK-AG-015", "MINK-LOW-007"}
LEGAL_SPECIAL = {
    "MINK-LOCAL-001": "FILTERING_REQUIRED_AND_HUMAN_APPROVAL",
    "MINK-LOW-006": "FILTERING_REQUIRED_AND_HUMAN_APPROVAL",
    "MINK-SCI-021": "OBLIGATIONS_REVIEW_REQUIRED",
}

FIELDS = [
    "record_id", "canonical_dataset_name", "source_family_id", "family_role",
    "prior_selection_status", "access_status", "access_verdict", "legal_verdict",
    "license_expression", "has_phase_f_stats", "acquired_in_recovery",
    "verified_file_count", "verified_bytes", "pipeline_disposition",
    "original_finalizer_classification", "candidate_status", "status_reason_code",
    "status_reason", "proposed_treatment", "legal_gate", "privacy_gate",
    "benchmark_gate", "tokenizer_gate", "required_approval", "evidence_refs",
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    master = {r["record_id"]: r for r in csv.DictReader(open(MASTER, encoding="utf-8"))}
    phase_a = load_json(os.path.join(STAGING, "audit", "phase_a_reconciliation.json"))
    phase_bc = {r["record_id"]: r for r in load_json(
        os.path.join(STAGING, "audit", "phase_bc_verification.json"))["records"]}
    phase_f = {r["record_id"]: r for r in load_json(
        os.path.join(STAGING, "audit", "phase_f_dataset_dispositions.json"))["entries"]}
    ledger = load_json(os.path.join(
        STAGING, "deliverables", "MINK_DATASET_EXCLUSION_LEDGER.json"))["records"]
    ledger_by_id = {r["original_dataset_id"]: r for r in ledger}

    rows = []
    for rec in phase_a["records"]:
        rid = rec["record_id"]
        mr = master[rid]
        bc = phase_bc[rid]
        pf = phase_f.get(rid)
        lg = ledger_by_id[rid]
        acquired = pf is not None
        original = lg["final_classification"]
        legal = bc["legal_verdict"]
        access = bc["access_verdict"]

        if rid == "MINK-SCI-010":
            status = "UNSUPPORTED_FORMAT"
            code = "GENOMIC_FASTA_TSV_NOT_READABLE"
            reason = ("The only recovered payload is 16S rRNA FASTA/taxonomy; the pipeline "
                      "cannot ingest it and it contributes no computational text.")
            treatment = "EXCLUDE as unsupported format unless a dedicated, separately approved reader is built."
            legal_gate = "PRELIMINARY_ACCEPTABLE_HUMAN_SIGNOFF_REQUIRED"
            privacy_gate = "NOT_APPLICABLE_UNSUPPORTED"
            benchmark_gate = "NOT_APPLICABLE_UNSUPPORTED"
            tokenizer_gate = "NOT_APPLICABLE_ZERO_RECORDS"
            approval = "A-05 SCI-010 exclusion decision"
        elif acquired:
            status = "LEGAL_REVIEW_REQUIRED"
            if rid in ("MINK-LOCAL-001", "MINK-LOW-006"):
                code = "MIXED_LICENSE_FILTER_AND_HUMAN_SIGNOFF"
                reason = "Mixed-license source; staged filter is implemented but not legally approved."
                treatment = "ACCEPT_AFTER_FILTERING only after legal approval of the filter policy."
            elif rid == "MINK-SCI-021":
                code = "NOTICE_OBLIGATION_AND_HUMAN_SIGNOFF"
                reason = "MIT-style license with sub-component notice obligations; notice pack prepared, approval pending."
                treatment = "ACCEPT_WITH_OBLIGATIONS only after notice review and legal sign-off."
            else:
                code = "PRELIMINARY_LICENSE_ACCEPTABLE_HUMAN_SIGNOFF_PENDING"
                reason = "License evidence is preliminary acceptable; no authorized human legal sign-off exists."
                treatment = "ACCEPT only after legal, privacy, benchmark and tokenizer gates close."
            legal_gate = LEGAL_SPECIAL.get(
                rid, "PRELIMINARY_ACCEPTABLE_HUMAN_SIGNOFF_REQUIRED")
            privacy_gate = "REVIEW_REQUIRED"
            benchmark_gate = ("NAMED_BENCHMARK_RISK" if rid in NAMED_BENCHMARK_RISK
                              else "NO_AUTHORITATIVE_EVAL_MANIFEST")
            tokenizer_gate = "BLOCKED_NO_APPROVED_CORPUS_OR_TOKENIZER"
            approval = "A-01/A-02/A-04/A-06"
        elif original == "PENDING_FULL_DOWNLOAD":
            status = "INSUFFICIENT_EVIDENCE"
            code = "NOT_ACQUIRED_NO_CONTENT_EVIDENCE"
            reason = ("Source is accessible and has metadata evidence, but no artifact was acquired "
                      "in the bounded mission; no content-level quality, privacy or contamination test exists.")
            treatment = "DEFER. Do not represent as downloaded or ingested. Reassess only in a future acquisition mission."
            legal_gate = "NOT_ASSESSED_NO_CONTENT"
            privacy_gate = "NOT_ASSESSED_NO_CONTENT"
            benchmark_gate = "NOT_ASSESSED_NO_CONTENT"
            tokenizer_gate = "NOT_APPLICABLE_NOT_ACQUIRED"
            approval = "A-07 acquisition scope (not requested)"
        else:
            if original == "EXCLUDED_DUPLICATE":
                status = "DUPLICATE_SOURCE"
                code = "DUPLICATE_OR_SUPERSEDED"
                reason = "Duplicate, derivative, superseded or historical tiny sample; no independent corpus value."
                treatment = "EXCLUDE permanently while the canonical source is available."
            elif original in ("EXCLUDED_CONSENT_REQUIRED", "EXCLUDED_AUTHENTICATION_REQUIRED",
                              "EXCLUDED_UNAVAILABLE", "EXCLUDED_HTTP_FAILURE"):
                status = "INACCESSIBLE_OR_UNAVAILABLE"
                code = "ACCESS_GATE_FAILED"
                reason = f"Access gate failed: {access}."
                treatment = "EXCLUDE until the access gate is independently re-verified."
            elif original in ("EXCLUDED_LICENSE", "EXCLUDED_LICENSE_UNCLEAR"):
                status = "EXCLUDE"
                code = "LEGAL_GATE_FAILED"
                reason = f"Legal gate failed: {legal}."
                treatment = "EXCLUDE unless authoritative license evidence changes."
            elif rid in EVAL_IDS:
                status = "EXCLUDE"
                code = "HELD_OUT_EVALUATION_BENCHMARK"
                reason = "Held-out evaluation benchmark; excluded to prevent benchmark contamination."
                treatment = "EXCLUDE from training; reserve for evaluation."
            else:
                status = "EXCLUDE"
                code = "OUT_OF_SCOPE_OR_LOW_QUALITY"
                reason = "Out of MINK scope/modality or internal smoke fixture with no production training value."
                treatment = "EXCLUDE from the training corpus."
            legal_gate = "NOT_APPLICABLE_EXCLUDED" if status != "EXCLUDE" or code != "LEGAL_GATE_FAILED" else "FAILED"
            privacy_gate = "NOT_APPLICABLE_EXCLUDED"
            benchmark_gate = "NOT_APPLICABLE_EXCLUDED"
            tokenizer_gate = "NOT_APPLICABLE_EXCLUDED"
            approval = "None; exclusion is final for this mission."

        rows.append({
            "record_id": rid,
            "canonical_dataset_name": mr["dataset_name"],
            "source_family_id": rec["source_family_id"],
            "family_role": rec["family_role"],
            "prior_selection_status": mr["selection_status"],
            "access_status": mr["access_status"],
            "access_verdict": access,
            "legal_verdict": legal,
            "license_expression": mr["license_expression"],
            "has_phase_f_stats": bool(pf),
            "acquired_in_recovery": acquired,
            "verified_file_count": bc["verified_data_file_count"],
            "verified_bytes": bc["verified_data_size_bytes"],
            "pipeline_disposition": pf["disposition"] if pf else "NOT_INGESTED",
            "original_finalizer_classification": original,
            "candidate_status": status,
            "status_reason_code": code,
            "status_reason": reason,
            "proposed_treatment": treatment,
            "legal_gate": legal_gate,
            "privacy_gate": privacy_gate,
            "benchmark_gate": benchmark_gate,
            "tokenizer_gate": tokenizer_gate,
            "required_approval": approval,
            "evidence_refs": " | ".join(filter(None, [
                os.path.join(STAGING, "audit", "MINK_LICENSE_REGISTRY.json"),
                os.path.join(STAGING, "audit", "phase_f_dataset_dispositions.json") if pf else "",
                os.path.join(STAGING, "deliverables", "MINK_DATASET_EXCLUSION_LEDGER.json"),
            ])),
        })

    rows.sort(key=lambda r: r["record_id"])
    ids = [r["record_id"] for r in rows]
    counts = Counter(r["candidate_status"] for r in rows)
    source_families = len({r["source_family_id"] for r in rows})
    summary = {
        "generated_by": "scripts/build_candidate_reconciliation.py",
        "candidates": len(rows),
        "unique_record_ids": len(set(ids)),
        "duplicate_record_ids": [x for x, n in Counter(ids).items() if n > 1],
        "canonical_source_families": source_families,
        "status_counts": dict(sorted(counts.items())),
        "acquired_in_recovery": sum(1 for r in rows if r["acquired_in_recovery"]),
        "not_acquired": sum(1 for r in rows if not r["acquired_in_recovery"]),
        "legally_preliminary_acceptable": sum(
            1 for r in rows if r["legal_gate"] == "PRELIMINARY_ACCEPTABLE_HUMAN_SIGNOFF_REQUIRED"),
        "explicit_human_approvals_required": sum(
            1 for r in rows if r["candidate_status"] == "LEGAL_REVIEW_REQUIRED"),
        "accepted": 0,
        "reconciles_exact": sum(counts.values()) == 130 and len(rows) == 130,
        "note": "No candidate is accepted. INSUFFICIENT_EVIDENCE is an explicit hold for sources never acquired, not an acceptance.",
    }

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"summary": summary, "records": rows}, f, indent=2)
        f.write("\n")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

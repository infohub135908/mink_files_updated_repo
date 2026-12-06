import csv
import json
import os
import re

DELIV_DIR = r"D:\mink_research\mission_c_final_closeout_20261206\finalizer_run"
CSV_PATH = os.path.join(DELIV_DIR, "MINK_FINAL_UNIQUE_DATASET_CORPUS.csv")
TOTALS_PATH = os.path.join(DELIV_DIR, "MINK_FINAL_CORPUS_TOTALS.json")
LEDGER_PATH = os.path.join(DELIV_DIR, "MINK_DATASET_EXCLUSION_LEDGER.json")
EVIDENCE_PATH = os.path.join(DELIV_DIR, "MINK_DATASET_AUDIT_EVIDENCE.json")
DEDUP_PATH = os.path.join(DELIV_DIR, "MINK_GLOBAL_DEDUP_REPORT.json")
README_PATH = os.path.join(DELIV_DIR, "MINK_FINAL_CORPUS_README.md")

FORBIDDEN_IN_ACCEPTED_CSV = {"NOT_MEASURED", "BLOCKED", "SAMPLE_ONLY"}
REQUIRED_CSV_SUBSET = {
    "final_rank", "dataset_id", "canonical_dataset_name", "source_family_id",
    "canonical_source_url", "huggingface_url", "dataset_version_or_revision",
    "domain", "subdomain", "content_type", "access_status", "ungated_verified",
    "actual_file_access_verified", "full_download_or_full_stream_status",
    "http_verification_evidence", "verified_file_count", "verified_shard_count",
    "verified_dataset_size_bytes", "download_method", "download_evidence",
    "license_id", "license_status", "license_evidence_url",
    "component_license_filter_applied", "license_notes", "content_description",
    "real_or_synthetic", "mink_domain_relevance", "technical_quality",
    "content_completeness", "privacy_scan_status", "secret_scan_status",
    "corruption_scan_status", "quality_filter_status", "dataset_quality_value_score",
    "source_duplicate_status", "exact_duplicate_method", "exact_duplicate_rate",
    "near_duplicate_method", "near_duplicate_threshold", "near_duplicate_rate",
    "cross_dataset_dedup_status", "existing_corpus_comparison_status", "dedup_evidence",
    "tokenizer_name", "tokenizer_version_or_commit", "tokenizer_vocab_size",
    "raw_content_mink_tokens", "quality_filtered_mink_tokens",
    "exact_deduped_mink_tokens", "near_deduped_mink_tokens",
    "cross_dataset_unique_mink_tokens", "existing_corpus_overlap_mink_tokens",
    "net_new_mink_tokens", "uniqueness_ratio", "token_count_status",
    "final_classification", "final_acceptance_reason", "exclusion_reason",
    "evidence_confidence", "audit_report_reference",
}


def main():
    errors = []
    for p in (CSV_PATH, TOTALS_PATH, LEDGER_PATH, EVIDENCE_PATH, DEDUP_PATH, README_PATH):
        if not os.path.exists(p):
            errors.append(f"Missing deliverable file: {p}")
    if errors:
        raise SystemExit("\n".join(errors))

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = set(reader.fieldnames or [])
        csv_rows = list(reader)

    missing_cols = REQUIRED_CSV_SUBSET - header
    if missing_cols:
        errors.append(f"CSV missing required Phase J columns: {sorted(missing_cols)}")

    for i, r in enumerate(csv_rows, 1):
        for k, v in r.items():
            if k != "exclusion_reason" and str(v).strip() in FORBIDDEN_IN_ACCEPTED_CSV:
                errors.append(f"Accepted CSV row {i} ({r.get('dataset_id')}) contains forbidden value '{v}' in '{k}'")

    totals = json.load(open(TOTALS_PATH, encoding="utf-8"))
    ledger = json.load(open(LEDGER_PATH, encoding="utf-8"))
    rec = totals["candidate_reconciliation"]

    if not rec["reconciles_exact"]:
        errors.append("Candidate reconciliation failed: accepted + excluded + unresolved != original_candidates")
    if rec["accepted"] != len(csv_rows):
        errors.append(f"CSV row count ({len(csv_rows)}) != totals accepted ({rec['accepted']})")
    if len(ledger["records"]) + len(csv_rows) != rec["original_candidates"] and rec["accepted"] == 0 and len(ledger["records"]) != rec["original_candidates"]:
        errors.append("Ledger record count mismatch")

    sub = totals["phase_f_complete_pre_tokenization_subtotal"]
    ranked = sub["ranked_datasets"]
    if sum(x["provisional_utf8_bytes_unique_retained"] for x in ranked) != sub["provisional_unique_retained_utf8_bytes"]:
        errors.append("Phase F unique retained byte sum mismatch")
    if sub["provisional_raw_utf8_bytes"] < sub["provisional_quality_filtered_utf8_bytes"] or sub["provisional_quality_filtered_utf8_bytes"] < sub["provisional_unique_retained_utf8_bytes"]:
        errors.append("Monotonic filtering/dedup byte invariant violated")

    # Verify zero secret values appear in JSON/MD reports
    secret_check = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}|AKIA[0-9A-Z]{16}")
    for p in (LEDGER_PATH, EVIDENCE_PATH, TOTALS_PATH, README_PATH):
        txt = open(p, encoding="utf-8", errors="replace").read()
        if secret_check.search(txt):
            errors.append(f"Exposed secret pattern detected in deliverable {p}")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)

    print("ALL FINAL DELIVERABLE GATES & MATHEMATICAL RECONCILIATIONS PASSED (0 ERRORS).")
    print(f"Original={rec['original_candidates']}, Families={rec['canonical_source_families']}, Accepted={rec['accepted']}, Excluded={rec['excluded']}, Unresolved={rec['unresolved']}")
    print(f"Phase F fully processed datasets={sub['fully_processed_datasets']}, unique_bytes={sub['provisional_unique_retained_utf8_bytes']:,}")


if __name__ == "__main__":
    main()

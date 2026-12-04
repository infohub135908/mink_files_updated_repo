import csv
from collections import Counter

CSV_PATH = r"D:\code\mink\MINK_MASTER_DATASET_SELECTION.csv"

EXPECTED_COLUMNS = [
    "record_id", "dataset_name", "dataset_component", "publisher", "provider", "release_version",
    "huggingface_url", "official_source_url", "paper_url", "repository_url", "last_verified_utc",
    "access_status", "download_status", "downloadable_artifacts", "download_method", "access_evidence_url",
    "gating_or_agreement_requirements", "license_name", "license_expression", "license_scope",
    "license_evidence_url", "license_confidence", "commercial_use_status", "attribution_requirements",
    "sharealike_requirements", "copyleft_implications", "noncommercial_restrictions", "provenance_details",
    "unresolved_legal_issues", "primary_domains", "secondary_domains", "programming_languages",
    "content_description", "content_formats", "item_types", "task_types",
    "contains_real_tool_trajectories", "trajectory_structure", "execution_environment",
    "error_and_recovery_coverage", "tests_or_validation_evidence", "dataset_quality_evidence",
    "quality_assessment", "quality_risks", "privacy_risks", "security_risks",
    "benchmark_contamination_risks", "synthetic_content_status", "reported_item_count",
    "reported_size_bytes", "reported_token_count", "reported_tokenizer", "mink_token_count",
    "mink_tokenizer_version", "distinct_mink_token_ids", "deduplication_status",
    "deduplication_method", "within_dataset_duplicate_rate", "cross_corpus_duplicate_rate",
    "duplicate_content_removed", "unique_retained_items", "net_new_mink_tokens",
    "semantic_overlap_assessment", "overlap_candidates", "information_value_assessment",
    "novelty_assessment", "mink_relevance", "domain_coverage_contribution",
    "selection_status", "selection_rationale", "restrictions_and_limitations",
    "verification_status", "evidence_urls"
]

ALLOWED_SELECTION = {"CORE_SELECTED", "SELECTED_WITH_RESTRICTIONS", "CONDITIONAL_HIGH_VALUE", "EXCLUDED"}

with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    header = reader.fieldnames
    rows = list(reader)

errors = []
if header != EXPECTED_COLUMNS:
    errors.append(f"Header mismatch! Got {len(header)} cols vs expected {len(EXPECTED_COLUMNS)}")

seen_ids = set()
sel_counts = Counter()
acc_counts = Counter()

for idx, r in enumerate(rows, 2):
    rid = r["record_id"]
    if rid in seen_ids:
        errors.append(f"Duplicate record_id {rid} at row {idx}")
    seen_ids.add(rid)

    for c in EXPECTED_COLUMNS:
        if r.get(c) is None or str(r.get(c)).strip() == "":
            errors.append(f"Empty field {c} at {rid} (row {idx})")

    sel = r["selection_status"]
    acc = r["access_status"]
    sel_counts[sel] += 1
    acc_counts[acc] += 1

    if sel not in ALLOWED_SELECTION:
        errors.append(f"Invalid selection_status '{sel}' at {rid}")

    # Mandatory MINK tokenizer placeholders
    if r["mink_token_count"] != "NOT_MEASURED":
        errors.append(f"mink_token_count must be NOT_MEASURED at {rid}, got {r['mink_token_count']}")
    if r["mink_tokenizer_version"] != "NOT_AVAILABLE":
        errors.append(f"mink_tokenizer_version must be NOT_AVAILABLE at {rid}, got {r['mink_tokenizer_version']}")
    if r["distinct_mink_token_ids"] != "NOT_MEASURED":
        errors.append(f"distinct_mink_token_ids must be NOT_MEASURED at {rid}, got {r['distinct_mink_token_ids']}")
    if r["net_new_mink_tokens"] != "NOT_MEASURED":
        errors.append(f"net_new_mink_tokens must be NOT_MEASURED at {rid}, got {r['net_new_mink_tokens']}")

    # Strict CORE_SELECTED gate checks
    if sel == "CORE_SELECTED":
        if acc != "PUBLIC_UNGATED":
            errors.append(f"CORE_SELECTED row {rid} is not PUBLIC_UNGATED (got {acc})")
        if "NONE" not in r["sharealike_requirements"].upper():
            errors.append(f"CORE_SELECTED row {rid} has sharealike requirement: {r['sharealike_requirements']}")
        if "NONE" not in r["copyleft_implications"].upper():
            errors.append(f"CORE_SELECTED row {rid} has copyleft implication: {r['copyleft_implications']}")
        if "NONE" not in r["noncommercial_restrictions"].upper():
            errors.append(f"CORE_SELECTED row {rid} has NC restriction: {r['noncommercial_restrictions']}")
        if r["unresolved_legal_issues"] != "NONE_IDENTIFIED":
            errors.append(f"CORE_SELECTED row {rid} has unresolved legal issues: {r['unresolved_legal_issues']}")
        if "PROHIBITED" in r["commercial_use_status"].upper() or r["commercial_use_status"] == "UNKNOWN":
            errors.append(f"CORE_SELECTED row {rid} invalid commercial_use_status: {r['commercial_use_status']}")

    # Zero used for unmeasured metrics check
    for mcol in ("within_dataset_duplicate_rate", "cross_corpus_duplicate_rate", "duplicate_content_removed", "unique_retained_items"):
        if r[mcol] == "0" and r["deduplication_status"] in ("NOT_MEASURED", "NOT_APPLICABLE"):
            errors.append(f"Zero placeholder in unmeasured column {mcol} at {rid}")

print(f"Validated {len(rows)} rows x {len(header)} columns.")
print("Selection counts:", dict(sel_counts))
print("Access counts:", dict(acc_counts))
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)
else:
    print("ALL QUALITY GATES PASSED WITH 0 ERRORS.")

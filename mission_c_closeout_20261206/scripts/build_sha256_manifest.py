"""Emit SHA256_MANIFEST.txt for the closeout package.

Covers the 26 named deliverables, the staged filtered outputs, the notice pack,
the isolated finalizer outputs, the tokenizer artifacts, and the key audit JSONs.
Relative paths are printed from the workspace root.
"""
from __future__ import annotations

import hashlib
import os

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"

DELIVERABLES = [
    "MISSION_C_CLOSEOUT_REPORT.md",
    "CANDIDATE_DISPOSITION_RECONCILIATION.csv",
    "LICENSING_EVIDENCE_MATRIX.csv",
    "LEGAL_REVIEW_PACKAGE.md",
    "LOCAL_001_COMPONENT_FILTER_REPORT.md",
    "LOW_006_PER_ROW_LICENSE_REPORT.md",
    "SCI_021_ATTRIBUTION_VERIFICATION.md",
    "PII_PRIVACY_POLICY.md",
    "PII_SCAN_SUMMARY.json",
    "PII_REDACTION_MANIFEST.csv",
    "BENCHMARK_CONTAMINATION_REPORT.md",
    "BENCHMARK_EXCLUSION_MANIFEST.csv",
    "SCI_010_FINAL_DISPOSITION.md",
    "TOKENIZER_CANDIDATE_COMPARISON.csv",
    "TOKENIZER_FINALIZATION_REPORT.md",
    "MINK_TOKENIZER_MANIFEST.json",
    "MINK_TOKEN_ACCOUNTING.json",
    "MINK_TOKEN_ACCOUNTING.csv",
    "MODEL_TOKENIZER_CONTRACT_REPORT.md",
    "FINAL_CORPUS_MANIFEST.json",
    "FINAL_CORPUS_README.md",
    "FINALIZER_RUN_REPORT.md",
    "INDEPENDENT_VALIDATION_REPORT.md",
    "HUMAN_APPROVAL_REGISTER.csv",
    "FINAL_MISSION_C_VERDICT.md",
]

EXTRA = [
    "staging/LOCAL-001.filtered.clean.jsonl.gz",
    "staging/LOW-006.filtered.clean.jsonl.gz",
    "staging/SCI-021.filtered.clean.jsonl.gz",
    "staging/LOCAL-001.component_manifest.csv",
    "staging/LOW-006.per_row_license_manifest.csv",
    "staging/SCI-021.component_manifest.csv",
    "staging/SCI-021_notice_pack/PDEBench-LICENSE.txt",
    "staging/SCI-021_notice_pack/ATTRIBUTION.md",
    "finalizer_run/MINK_DATASET_AUDIT_EVIDENCE.json",
    "finalizer_run/MINK_DATASET_EXCLUSION_LEDGER.json",
    "finalizer_run/MINK_FINAL_CORPUS_README.md",
    "finalizer_run/MINK_FINAL_CORPUS_TOTALS.json",
    "finalizer_run/MINK_FINAL_UNIQUE_DATASET_CORPUS.csv",
    "finalizer_run/MINK_GLOBAL_DEDUP_REPORT.json",
    "audit/tokenizer_artifact_hashes.json",
    "audit/tokenizer_contract_check.json",
    "audit/pii_regression_results.json",
    "audit/privacy_benchmark_scan3_state.json",
    "audit/candidate_disposition_reconciliation.json",
    "audit/licensing_evidence_matrix.json",
    "audit/sci_010_source_hashes.json",
    "audit/local_001_filter.json",
    "audit/low_006_filter.json",
    "audit/sci_021_filter.json",
    "audit/validator_isolated.log",
    "audit/stage0_baseline.json",
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    lines = []
    total_bytes = 0
    missing = []
    for rel in DELIVERABLES + EXTRA:
        p = os.path.join(ROOT, rel.replace("/", os.sep))
        if not os.path.exists(p):
            missing.append(rel)
            continue
        size = os.path.getsize(p)
        total_bytes += size
        lines.append(f"{sha256(p)}  {size:>12}  {rel}")
    out = os.path.join(ROOT, "SHA256_MANIFEST.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# MINK Mission C closeout SHA-256 manifest\n")
        f.write("# format: sha256  bytes  relative_path\n")
        f.write(f"# files: {len(lines)}  total_bytes: {total_bytes}\n")
        for ln in lines:
            f.write(ln + "\n")
    print("wrote", out, "files", len(lines), "total_bytes", total_bytes)
    if missing:
        print("MISSING:")
        for m in missing:
            print("  -", m)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

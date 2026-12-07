"""Corrected finalizer V2.

Emits one complete decision per acquired dataset (all 42), never a truncated
placeholder. Fail-closed invariants are checked before writing:

  * 42 unique datasets with reconciled promoted/filtered/privacy/benchmark totals;
  * every gate is explicitly pending and every dataset has zero eligible records;
  * the training allowlist is empty;
  * all 10 approvals are PENDING;
  * no production tokenizer exists and token counts are NOT_MEASURED.

A blocked release is the expected outcome. An invariant violation is an error
(exit 1), not a blocked status.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "finalizer")
ELIG = os.path.join(V2, "eligible_corpus")
APP = os.path.join(V2, "approval")
TOK = os.path.join(V2, "tokenizer")


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    manifest = json.load(open(os.path.join(ELIG, "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json"),
                              encoding="utf-8"))
    packet = json.load(open(os.path.join(APP, "FINAL_APPROVAL_DECISION_PACKET_V2.json"),
                            encoding="utf-8"))
    register_path = os.path.join(APP, "APPROVAL_REGISTER_V2.csv")
    with open(register_path, newline="", encoding="utf-8") as f:
        register = list(csv.DictReader(f))
    contract = json.load(open(os.path.join(TOK, "TOKENIZER_MODEL_CONTRACT_REPORT.json"),
                              encoding="utf-8"))

    rows = manifest["per_dataset"]
    errors = []
    if len(rows) != 42:
        errors.append(f"per-dataset entries {len(rows)} != 42")
    ids = [r["dataset_id"] for r in rows]
    if len(set(ids)) != 42:
        errors.append("dataset ids are not unique")

    sums = Counter()
    for r in rows:
        sums["promoted_records"] += r["promoted_clean_records"]
        sums["promoted_bytes"] += r["promoted_clean_utf8_bytes"]
        sums["filtered_records"] += r["post_license_filter_records"]
        sums["filtered_bytes"] += r["post_license_filter_utf8_bytes"]
        sums["excluded_records"] += r["record_exclusions_required_before_training"]
        sums["excluded_bytes"] += r["record_exclusion_bytes"]
        sums["flagged"] += r["privacy_flagged_records"]
        sums["quarantine"] += r["privacy_quarantine_records"]
        sums["retain_pending"] += r["privacy_retain_pending_justification_records"]
        sums["strong_reserved"] += r["strong_eval_reserved_union"]
        if r["training_eligible_records"] != 0 or r["training_eligible_bytes"] != 0:
            errors.append(f"{r['dataset_id']} has nonzero eligible records/bytes")
        if r["included_in_training"]:
            errors.append(f"{r['dataset_id']} is marked included")
        for gate in ("license_gate", "privacy_gate", "benchmark_gate", "tokenizer_gate",
                     "final_acceptance_gate"):
            if not r[gate].startswith("PENDING"):
                errors.append(f"{r['dataset_id']} {gate} not pending: {r[gate]}")
        if r["privacy_cleared"]:
            errors.append(f"{r['dataset_id']} privacy_cleared is true")
        if r["production_tokenizer_exists"]:
            errors.append(f"{r['dataset_id']} production_tokenizer_exists is true")

    expected = {
        "promoted_records": 6973883, "promoted_bytes": 44592208994,
        "filtered_records": 6973861, "filtered_bytes": 44591876066,
        "excluded_records": 22, "excluded_bytes": 332928,
        "flagged": 615224, "quarantine": 450781, "retain_pending": 164443,
        "strong_reserved": 7257,
    }
    for k, v in expected.items():
        if sums[k] != v:
            errors.append(f"aggregate {k} {sums[k]} != {v}")

    allow_path = os.path.join(ELIG, "FINAL_TRAINING_ALLOWLIST.csv")
    with open(allow_path, newline="", encoding="utf-8") as f:
        allow_rows = list(csv.DictReader(f))
    if allow_rows:
        errors.append(f"training allowlist has {len(allow_rows)} data rows")

    if len(register) != 10:
        errors.append(f"approval register rows {len(register)} != 10")
    gate_states = {r["approval_id"]: r["status"] for r in register}
    if any(v != "PENDING" for v in gate_states.values()):
        errors.append(f"approval register contains non-pending state: {gate_states}")
    if packet["approvals_completed"] != 0:
        errors.append("packet reports completed approvals")
    if packet["status"] != "ALL_APPROVALS_PENDING":
        errors.append("packet status is not ALL_APPROVALS_PENDING")

    mc = contract["model"]
    prod = contract["production_tokenizer"]
    if prod["exists"]:
        errors.append("production tokenizer exists unexpectedly")
    if mc["vocab_size"] != 48000 or mc["actual_params_313m"] != 313467904:
        errors.append("model contract mismatch")
    if contract["token_accounting"]["status"] != "NOT_MEASURED":
        errors.append("token accounting is not NOT_MEASURED")

    gates = {
        "licensing": {
            "state": "PENDING_A01_A05",
            "approved_sources": 0,
            "acquired_sources": 42,
            "non_empty_sources": 41,
            "sources_with_local_evidence": 37,
            "sources_without_local_licence_file": 5,
            "blocking": True,
        },
        "privacy": {
            "state": "PENDING_A06",
            "scan_state": "V4_FULL_SCAN_COMPLETE",
            "privacy_cleared": False,
            "scanned_records": sums["promoted_records"],
            "flagged_records": sums["flagged"],
            "quarantined_records": sums["quarantine"],
            "retain_pending_justification_records": sums["retain_pending"],
            "v4_match_limit_census": "NOT_RUN",
            "v4_1_full_scan": "NOT_RUN",
            "redacted_corpus_exists": False,
            "blocking": True,
        },
        "benchmark": {
            "state": "PENDING_A07",
            "benchmark_cleared": False,
            "strong_eval_reserved_union": sums["strong_reserved"],
            "strong_eval_v4": 6903,
            "v3_only_historical": 354,
            "authoritative_suite_confirmed": False,
            "decontamination_complete": False,
            "blocking": True,
        },
        "tokenizer": {
            "state": "PENDING_A08",
            "production_tokenizer_exists": False,
            "mink_tokens": None,
            "token_status": "NOT_MEASURED",
            "blocking": True,
        },
        "approvals": {
            "state": "PENDING_A09_A10",
            "approvals_completed": 0,
            "approvals_total": 10,
            "approval_states": gate_states,
            "blocking": True,
        },
    }

    report = {
        "schema": "mink_finalizer_run/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "BLOCKED_GATES_OPEN",
        "training_ready": False,
        "all_gates_passed": False,
        "invariant_errors": errors,
        "invariants_passed": not errors,
        "candidate_reconciliation": {
            "total": 130, "accepted": 0, "excluded": 46, "held": 84,
            "arithmetic": "0 + 46 + 84 = 130",
        },
        "dataset_accounting": {
            "acquired_datasets": 42,
            "non_empty_datasets": 41,
            "unsupported_datasets": 1,
            "per_dataset_entries": len(rows),
            "promoted_records": sums["promoted_records"],
            "promoted_utf8_bytes": sums["promoted_bytes"],
            "logical_filtered_records": sums["filtered_records"],
            "logical_filtered_utf8_bytes": sums["filtered_bytes"],
            "record_exclusions_required_before_training": sums["excluded_records"],
            "record_exclusion_bytes": sums["excluded_bytes"],
            "final_eligible_records": 0,
            "final_eligible_bytes": 0,
            "final_mink_tokens": None,
            "token_status": "NOT_MEASURED",
        },
        "gates": gates,
        "production_tokenizer": {
            "exists": False, "algorithm": None, "vocab_size": None, "sha256": None,
        },
        "model_tokenizer_vocab_match": False,
        "model_parameters_313m": mc["actual_params_313m"],
        "model_vocab": mc["vocab_size"],
        "artifacts": {
            "eligible_manifest": {
                "path": "CORRECTION_RELEASE_V2/eligible_corpus/FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json",
                "sha256": sha(os.path.join(ELIG, "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json")),
            },
            "approval_packet": {
                "path": "CORRECTION_RELEASE_V2/approval/FINAL_APPROVAL_DECISION_PACKET_V2.json",
                "sha256": sha(os.path.join(APP, "FINAL_APPROVAL_DECISION_PACKET_V2.json")),
            },
            "training_allowlist": {
                "path": "CORRECTION_RELEASE_V2/eligible_corpus/FINAL_TRAINING_ALLOWLIST.csv",
                "sha256": sha(allow_path), "data_rows": 0,
            },
        },
        "notes": [
            "All ten approvals (A-01..A-10) are PENDING.",
            "The promoted clean corpus is not a training corpus.",
            "SCI-021 still requires removal of 22 excluded record hashes.",
            "Privacy scan completion is not privacy clearance.",
            "The evaluation reservation is not an authoritative benchmark.",
            "No production tokenizer exists; token counts are NOT_MEASURED.",
            "The final training allowlist is empty.",
        ],
    }

    # Complete per-dataset decision list (no placeholder/truncation).
    decisions = []
    for r in sorted(rows, key=lambda x: x["dataset_id"]):
        decisions.append({
            "dataset_id": r["dataset_id"],
            "promoted_clean_file": r["promoted_clean_file"],
            "promoted_clean_records": r["promoted_clean_records"],
            "post_license_filter_records": r["post_license_filter_records"],
            "privacy_flagged_records": r["privacy_flagged_records"],
            "strong_eval_reserved_union": r["strong_eval_reserved_union"],
            "license_gate": r["license_gate"],
            "filter_gate": r["filter_gate"],
            "privacy_gate": r["privacy_gate"],
            "benchmark_gate": r["benchmark_gate"],
            "tokenizer_gate": r["tokenizer_gate"],
            "final_acceptance_gate": r["final_acceptance_gate"],
            "included_in_training": False,
            "training_eligible_records": 0,
            "training_eligible_bytes": 0,
            "mink_tokens": None,
            "token_status": "NOT_MEASURED",
            "blocking_reasons": r["blocking_reasons"],
        })
    report["datasets"] = decisions

    decisions_path = os.path.join(OUT, "FINALIZER_DATASET_DECISIONS.csv")
    with open(decisions_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "dataset_id", "promoted_clean_file", "promoted_clean_records",
            "post_license_filter_records", "privacy_flagged_records",
            "strong_eval_reserved_union", "license_gate", "filter_gate", "privacy_gate",
            "benchmark_gate", "tokenizer_gate", "final_acceptance_gate",
            "included_in_training", "training_eligible_records", "training_eligible_bytes",
            "mink_tokens", "token_status", "blocking_reasons"])
        w.writeheader()
        for d in decisions:
            out = dict(d)
            out["blocking_reasons"] = ";".join(d["blocking_reasons"])
            w.writerow(out)
    report["artifacts"]["dataset_decisions_csv"] = {
        "path": "CORRECTION_RELEASE_V2/finalizer/FINALIZER_DATASET_DECISIONS.csv",
        "sha256": sha(decisions_path),
    }

    run_path = os.path.join(OUT, "FINALIZER_RUN_REPORT_V2.json")
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    corpus_manifest = {
        "schema": "mink_final_corpus_manifest/2",
        "generated_utc": report["generated_utc"],
        "status": "BLOCKED_PENDING_APPROVALS",
        "training_ready": False,
        "accepted_datasets": 0,
        "acquired_datasets": 42,
        "non_empty_datasets": 41,
        "unsupported_datasets": 1,
        "promoted_records": sums["promoted_records"],
        "promoted_utf8_bytes": sums["promoted_bytes"],
        "logical_filtered_records": sums["filtered_records"],
        "logical_filtered_utf8_bytes": sums["filtered_bytes"],
        "final_eligible_records": 0,
        "final_eligible_bytes": 0,
        "mink_tokens": None,
        "token_status": "NOT_MEASURED",
        "training_allowlist": report["artifacts"]["training_allowlist"],
        "tokenizer": {
            "status": "NOT_FINALIZED", "algorithm": None, "vocab_size": None, "sha256": None,
            "synthetic_contract_checks_passed": 34, "synthetic_contract_checks_total": 34,
        },
        "gate_states": {k: v["state"] for k, v in gates.items()},
        "datasets": decisions,
    }
    manifest_path = os.path.join(OUT, "FINAL_CORPUS_MANIFEST_V2.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(corpus_manifest, f, indent=2)
        f.write("\n")

    md = f"""# MINK Final Corpus Manifest V2 (Correction Release)

Generated: `{report['generated_utc']}`  
Status: **BLOCKED_PENDING_APPROVALS** — training ready: **NO**

## Summary

- Candidates: 130 — accepted 0, excluded/not acquired 46, held 84.
- Acquired datasets: 42 (41 non-empty + 1 unsupported).
- Promoted clean corpus: **{sums['promoted_records']:,} records / {sums['promoted_bytes']:,} UTF-8 bytes**.
- Logical licence-filtered corpus: **{sums['filtered_records']:,} records / {sums['filtered_bytes']:,} UTF-8 bytes**.
- Record exclusions still required: **{sums['excluded_records']} SCI-021 rows / {sums['excluded_bytes']:,} bytes**.
- Privacy flags: **{sums['flagged']:,}** ({sums['quarantine']:,} quarantine + {sums['retain_pending']:,} retain-pending).
- Strong-eval reservations: **{sums['strong_reserved']:,}**.
- Final eligible records: **0**.
- MINK tokens: **NOT_MEASURED**.
- Production tokenizer: **NONE**.
- Finalizer invariants: **{'PASS' if not errors else 'FAIL'}**.

## Gates

| Gate | State | Blocking |
|---|---|---|
| Licensing A-01..A-05 | PENDING | yes |
| Privacy A-06 | PENDING | yes |
| Benchmark A-07 | PENDING | yes |
| Tokenizer A-08 | PENDING | yes |
| Approvals A-09..A-10 | 0/10 approved | yes |

## Complete per-dataset decisions

All **42** datasets are listed in `FINALIZER_DATASET_DECISIONS.csv` and in
`FINAL_CORPUS_MANIFEST_V2.json`. Every dataset has zero training-eligible records
and explicit blocking reasons. No placeholder or truncated list is used.

## Blocking warnings

- All ten human approvals remain PENDING; no approval is inferred.
- `MINK-SCI-021` promoted clean still contains 234 rows; 22 must be removed by hash.
- The v4.0 privacy scan is complete, but the v4.1 full match-limit census is `NOT_RUN`.
- Complete decontamination is not certified; near-duplicate/semantic/task-level methods are absent.
- The training allowlist is header-only.

## Next steps

1. Resolve A-01..A-09 with explicit authorized human decisions.
2. Remove the 22 SCI-021 excluded hashes and revalidate the retained 212.
3. Run the v4.1 full-corpus match-limit census and decide redaction/withdrawal.
4. Confirm the authoritative evaluation suites and exclusion scopes (A-07).
5. Train and freeze a production tokenizer only after the eligible corpus exists.
6. Rerun the finalizer and independent validator, then decide A-10.
"""
    with open(os.path.join(OUT, "FINAL_CORPUS_README_V2.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps({
        "status": report["status"],
        "datasets": len(decisions),
        "promoted_records": sums["promoted_records"],
        "filtered_records": sums["filtered_records"],
        "eligible_records": 0,
        "approvals": "0/10",
        "invariants_passed": not errors,
        "errors": errors,
        "run_report": run_path,
    }, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

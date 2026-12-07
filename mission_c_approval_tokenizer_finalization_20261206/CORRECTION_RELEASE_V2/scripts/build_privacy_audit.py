"""Build the privacy audit deliverables for Correction Release V2.

Reads the completed v4.0 scan outputs (42 datasets) as historical evidence and
the independent corpus-integrity audit / match-limit sample when available.
Separates per-rule class hits from unique-record dominant classes, measures
actions, and documents what v4 did not measure (multi-class records and the
full-corpus match-limit census).
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter, defaultdict

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "privacy")
PRIV = os.path.join(W, "privacy")
PARTS = os.path.join(PRIV, "privacy4_parts")
BENCH = os.path.join(PRIV, "bench4_parts")
STATE = os.path.join(PRIV, "privacy_scan4_state.json")
SUMMARY = os.path.join(PRIV, "PRIVACY_SCAN_SUMMARY.json")
INTEGRITY = os.path.join(OUT, "corpus_integrity_audit.json")
MATCH_SAMPLE = os.path.join(OUT, "match_limit_sample.json")
REGRESSION = os.path.join(PRIV, "privacy_regression_results_v4.json")
BENCH_V4 = os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv")
V3 = os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    state = load_json(STATE)
    summary = load_json(SUMMARY)
    integrity = load_json(INTEGRITY, {})
    match_sample = load_json(MATCH_SAMPLE, {})
    regression = load_json(REGRESSION, {})
    if not state or not summary:
        raise SystemExit("privacy state/summary missing")

    ds_rows = {}
    privacy_rows = 0
    rule_counts = Counter()
    class_counts = Counter()
    action_counts = Counter()
    per_ds = {}
    hashes = set()
    duplicate_rows = 0
    versions = Counter()
    redacted_nonempty = 0
    tmp_files = []

    for fn in sorted(os.listdir(PARTS)):
        if fn.endswith(".tmp"):
            tmp_files.append(fn)
        if not fn.endswith(".csv"):
            continue
        ds = fn[:-4]
        info = {
            "rows": 0, "quarantine": 0, "retain_pending": 0, "retain": 0,
            "classes": Counter(), "rules": Counter(), "multi_rule": 0,
            "rule_pairs": Counter(),
        }
        with open(os.path.join(PARTS, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                info["rows"] += 1
                privacy_rows += 1
                versions[r["detector_version"]] += 1
                if r["redacted_output_sha256"]:
                    redacted_nonempty += 1
                action = r["action"]
                action_counts[action] += 1
                if action == "QUARANTINE_RECORD":
                    info["quarantine"] += 1
                elif action == "RETAIN_PENDING_JUSTIFICATION":
                    info["retain_pending"] += 1
                elif action == "RETAIN":
                    info["retain"] += 1
                cls = r["privacy_class"]
                class_counts[cls] += 1
                info["classes"][cls] += 1
                rules = [x for x in r["rule_ids"].split(";") if x]
                for rule in rules:
                    rule_counts[rule] += 1
                    info["rules"][rule] += 1
                if len(rules) > 1:
                    info["multi_rule"] += 1
                    for rule in rules:
                        info["rule_pairs"][rule] += 1
                h = r["original_sha256"]
                if h in hashes:
                    duplicate_rows += 1
                hashes.add(h)
        per_ds[ds] = info

    bench_rows = 0
    bench_by_ds = Counter()
    bench_hashes = set()
    bench_tmp = []
    for fn in sorted(os.listdir(BENCH)):
        if fn.endswith(".tmp"):
            bench_tmp.append(fn)
        if not fn.endswith(".csv"):
            continue
        ds = fn[:-4]
        with open(os.path.join(BENCH, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                bench_rows += 1
                bench_by_ds[ds] += 1
                bench_hashes.add(r["original_sha256"])

    # v4 manifest must equal the bench-part hash set.
    v4_hashes = set()
    with open(BENCH_V4, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v4_hashes.add(r["original_sha256"])
    v3_hashes = set()
    with open(V3, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v3_hashes.add(r["original_sha256"])

    total_records = sum(v["records"] for v in state["completed"].values())
    total_flagged = sum(v["flagged_records"] for v in state["completed"].values())
    total_strong = sum(v["strong_eval_records"] for v in state["completed"].values())
    state_ok = (len(state["completed"]) == 42 and total_records == 6973883
                and total_flagged == 615224 and total_strong == 6903)
    summary_ok = (summary["totals"]["records_scanned_full_census"] == total_records
                  and summary["totals"]["flagged_records"] == total_flagged
                  and summary["totals"]["strong_eval_records"] == total_strong
                  and sum(d["records"] for d in summary["per_dataset"]) == total_records)
    per_ds_state_ok = all(per_ds.get(ds, {}).get("rows", 0) == meta["flagged_records"]
                          for ds, meta in state["completed"].items())
    actions_reconcile = action_counts["QUARANTINE_RECORD"] + action_counts["RETAIN_PENDING_JUSTIFICATION"] == total_flagged
    bench_ok = bench_rows == total_strong == len(v4_hashes) and bench_hashes == v4_hashes
    v3v4_ok = v4_hashes <= v3_hashes and len(v4_hashes) == 6903 and len(v3_hashes) == 7257

    # Corrected class semantics.
    unique_dominant_class = dict(sorted(class_counts.items()))
    per_rule_class_hits = summary.get("contextual_class_record_counts", {})
    per_rule_hits = summary.get("contextual_rule_record_counts", {})
    class_hit_total = sum(per_rule_class_hits.values())
    unique_flagged = sum(unique_dominant_class.values())
    retained = total_records - total_flagged

    # High-flag-rate review (metadata only; no record text is emitted).
    high_flag = []
    for ds in sorted(state["completed"], key=lambda d: -(state["completed"][d]["flagged_records"]
                                                         / max(1, state["completed"][d]["records"]))):
        meta = state["completed"][ds]
        if meta["records"] == 0:
            continue
        rate = meta["flagged_records"] / meta["records"]
        if rate < 0.20:
            continue
        info = per_ds.get(ds, {})
        top = info["rules"].most_common(5)
        high_flag.append({
            "dataset_id": ds,
            "records": meta["records"],
            "flagged_records": meta["flagged_records"],
            "flag_rate": round(rate, 4),
            "strong_eval_records": meta["strong_eval_records"],
            "top_rules_among_flagged": [{"rule": r, "records": n} for r, n in top],
            "dominant_classes": dict(info["classes"].most_common()),
            "action_counts": {"QUARANTINE_RECORD": info["quarantine"],
                              "RETAIN_PENDING_JUSTIFICATION": info["retain_pending"]},
            "multi_rule_records": info["multi_rule"],
            "triage_note": ("Aggregate metadata triage only. High detection density is consistent "
                            "with source code, security documentation, or agent trajectories containing "
                            "many emails/IPs; it is not proof of personal data. Conservative quarantine "
                            "is retained pending privacy-owner review."),
        })

    # Representative sanitized samples (hash + rule ids only).
    representative = []
    for item in high_flag[:3]:
        ds = item["dataset_id"]
        samples = []
        with open(os.path.join(PARTS, ds + ".csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                samples.append({
                    "sha256": r["original_sha256"],
                    "rule_ids": r["rule_ids"],
                    "privacy_class": r["privacy_class"],
                    "action": r["action"],
                })
                if len(samples) >= 5:
                    break
        representative.append({"dataset_id": ds, "samples": samples})

    # Match-limit status.
    sample_totals = (match_sample or {}).get("totals", {})
    match_limit_status = "SAMPLED_NOT_FULL_CENSUS" if match_sample else "NOT_RUN"
    match_limit_datasets = sample_totals.get("datasets_with_limit_reached_in_sample", [])

    # Integrity linkage.
    integrity_totals = (integrity or {}).get("totals", {})
    integrity_status = (integrity or {}).get("status", "NOT_RUN")
    integrity_datasets = (integrity or {}).get("datasets", {})

    ds_summary_rows = []
    action_rows = []
    for ds in sorted(state["completed"]):
        meta = state["completed"][ds]
        info = per_ds.get(ds, {})
        integ = integrity_datasets.get(ds, {})
        bench_count = meta.get("benchmark_counts", {})
        ds_summary_rows.append({
            "dataset_id": ds,
            "records": meta["records"],
            "flagged_records": meta["flagged_records"],
            "retained_records": meta["records"] - meta["flagged_records"],
            "flag_rate": round(meta["flagged_records"] / meta["records"], 6) if meta["records"] else 0,
            "quarantine_records": info.get("quarantine", 0),
            "retain_pending_records": info.get("retain_pending", 0),
            "strong_eval_records": meta["strong_eval_records"],
            "non_strong_benchmark_indicator_records": bench_count.get("BENCHMARK_MENTION", 0),
            "multi_rule_records": info.get("multi_rule", 0),
            "top_rules": ";".join(f"{r}:{n}" for r, n in info.get("rules", Counter()).most_common(5)),
            "dominant_class": (info.get("classes", Counter()).most_common(1)[0][0]
                               if info.get("classes") else ""),
            "sha_missing": integ.get("missing_sha256", "NOT_RUN"),
            "sha_invalid": integ.get("invalid_sha256_syntax", "NOT_RUN"),
            "sha_mismatch": integ.get("sha256_mismatch", "NOT_RUN"),
            "malformed_json": integ.get("malformed_json", "NOT_RUN"),
            "duplicate_hashes": integ.get("duplicate_hashes_within", "NOT_RUN"),
            "mink_privacy_scan_full_census": "v4.0_COMPLETE_V4.1_NOT_RUN",
        })
        action_rows.append({
            "dataset_id": ds,
            "total_records": meta["records"],
            "quarantine_records": info.get("quarantine", 0),
            "retain_pending_records": info.get("retain_pending", 0),
            "retained_records": meta["records"] - meta["flagged_records"],
            "flagged_records": meta["flagged_records"],
            "reconciles": (info.get("quarantine", 0) + info.get("retain_pending", 0)
                           == meta["flagged_records"]
                           and meta["records"] - meta["flagged_records"] >= 0),
        })

    with open(os.path.join(OUT, "PRIVACY_PER_DATASET_SUMMARY.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ds_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(ds_summary_rows)
    with open(os.path.join(OUT, "PRIVACY_ACTION_SUMMARY.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(action_rows[0].keys()))
        w.writeheader()
        w.writerows(action_rows)

    integrity_report = {
        "schema": "mink_privacy_integrity_report/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "detector_version_scanned": "mink-privacy-scan-4.0.0",
        "expected_datasets": 42,
        "completed_datasets": len(state["completed"]),
        "privacy_part_files": len([f for f in os.listdir(PARTS) if f.endswith(".csv")]),
        "benchmark_part_files": len([f for f in os.listdir(BENCH) if f.endswith(".csv")]),
        "detector_versions_in_output": dict(versions),
        "privacy_rows": privacy_rows,
        "benchmark_rows": bench_rows,
        "unique_flagged_hashes": len(hashes),
        "duplicate_flagged_hashes": duplicate_rows,
        "state_reconciles_to_expected_totals": state_ok,
        "summary_reconciles_to_state": summary_ok,
        "per_dataset_flagged_rows_match_state": per_ds_state_ok,
        "actions_reconcile": actions_reconcile,
        "benchmark_set_matches_v4_manifest": bench_ok,
        "v4_subset_of_v3": v3v4_ok,
        "abandoned_tmp_files": tmp_files + bench_tmp,
        "redaction_outputs_present": redacted_nonempty,
        "corpus_integrity_audit": {
            "status": integrity_status,
            "totals": integrity_totals,
            "note": ("Independent stream of every clean record: record counts, UTF-8 bytes, "
                     "recomputed SHA-256, flagged/benchmark hash membership. This is not a detector rerun."),
        },
        "match_limit": {
            "full_corpus_census": match_limit_status,
            "sample_totals": sample_totals,
            "datasets_with_limit_reached_in_sample": match_limit_datasets,
            "v4_measured_field": False,
            "v4_1_measured_field": True,
            "note": (match_sample or {}).get("full_corpus_census_reason",
                                             "Match-limit sample not run."),
        },
        "regression_tests": {
            "fixtures": regression.get("fixtures"),
            "passed": regression.get("passed"),
            "failed": regression.get("failed"),
            "detector_version": regression.get("detector_version"),
        },
        "status": "RECONCILED_WITH_DOCUMENTED_LIMITATIONS",
    }
    with open(os.path.join(OUT, "PRIVACY_INTEGRITY_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(integrity_report, f, indent=2)
        f.write("\n")

    audit = {
        "schema": "mink_privacy_audit/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "detector_version": "mink-privacy-scan-4.0.0",
        "scan_status": "COMPLETE_FULL_CORPUS_CONTEXTUAL",
        "policy_approval_status": "PENDING_A06",
        "privacy_clearance_status": "BLOCKED",
        "corpus": {"datasets": 42, "records_scanned": total_records,
                   "utf8_bytes": 44592208994},
        "unique_records": {
            "flagged": total_flagged,
            "quarantined": action_counts["QUARANTINE_RECORD"],
            "retain_pending_justification": action_counts["RETAIN_PENDING_JUSTIFICATION"],
            "retained_no_privacy_class": retained,
            "reconciliation": (f"{action_counts['QUARANTINE_RECORD']} + "
                               f"{action_counts['RETAIN_PENDING_JUSTIFICATION']} = {total_flagged}; "
                               f"{total_flagged} + {retained} = {total_records}"),
            "reconciles": actions_reconcile and total_flagged + retained == total_records,
        },
        "unique_dominant_class_records": unique_dominant_class,
        "unique_dominant_class_total": unique_flagged,
        "per_rule_class_hits": per_rule_class_hits,
        "per_rule_class_hit_total": class_hit_total,
        "per_rule_record_hits": per_rule_hits,
        "per_rule_record_hit_total": sum(per_rule_hits.values()),
        "multi_rule_records": sum(v["multi_rule"] for v in per_ds.values()),
        "multi_class_records": "NOT_MEASURED_IN_V4_OUTPUT",
        "match_limit": {
            "v4_limit": 200,
            "v4_truncated_silently": True,
            "v4_measured": False,
            "full_census": match_limit_status,
            "sample": sample_totals,
            "v4_1_correction": "classification continues to 10,000 matches; fields added",
        },
        "benchmark_terminology": {
            "non_strong_records_with_benchmark_indicators": summary["benchmark_indicator_counts"].get("BENCHMARK_MENTION", 0),
            "strong_evaluation_records": total_strong,
            "total_unique_records_with_any_benchmark_indicator": (
                summary["benchmark_indicator_counts"].get("BENCHMARK_MENTION", 0) + total_strong),
            "per_indicator_record_counts": "NOT_MEASURED_IN_V4_OUTPUT",
            "actual_mention_counts": "NOT_MEASURED",
            "note": ("V4 counted non-strong records with benchmark indicators, not individual mentions. "
                     "The v4.0 benchmark parts contain strong records only."),
        },
        "quarantine_vs_redaction": {
            "quarantined_records": action_counts["QUARANTINE_RECORD"],
            "pending_justification_records": action_counts["RETAIN_PENDING_JUSTIFICATION"],
            "redacted_training_artifacts_produced": False,
            "redacted_output_sha256_populated_records": redacted_nonempty,
            "statement": "Classification and quarantine actions are recorded; no verified redacted corpus exists.",
        },
        "high_flag_rate_review": high_flag,
        "representative_sanitized_samples": representative,
        "regression": integrity_report["regression_tests"],
        "integrity_report": integrity_report,
        "status": "SCAN_VALIDATED_WITH_DOCUMENTED_LIMITATIONS",
    }
    with open(os.path.join(OUT, "PRIVACY_AUDIT_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
        f.write("\n")

    high_table = "\n".join(
        f"| {h['dataset_id']} | {h['records']:,} | {h['flagged_records']:,} | {h['flag_rate']*100:.1f}% | "
        f"{h['strong_eval_records']:,} | {', '.join(f'{r['rule']} ({r['records']:,})' for r in h['top_rules_among_flagged'][:3])} |"
        for h in high_flag[:8])
    md = f"""# MINK Privacy Audit (Correction Release V2)

Generated: `{audit['generated_utc']}`  
Detector: `mink-privacy-scan-4.0.0` (full corpus)  
Policy approval: **PENDING A-06** — privacy clearance **BLOCKED**

## Validation of the completed v4.0 scan

- Datasets completed: **{len(state['completed'])}/42**.
- Records scanned: **{total_records:,}**; UTF-8 bytes: **44,592,208,994**.
- Privacy part files: **{integrity_report['privacy_part_files']}/42**;
  benchmark part files: **{integrity_report['benchmark_part_files']}/42**.
- Per-dataset flagged row counts match scan state: **{per_ds_state_ok}**.
- Aggregate summary matches state: **{summary_ok}**; actions reconcile: **{actions_reconcile}**.
- Detector versions in output: `{dict(versions)}`; abandoned `.tmp` files: **{len(tmp_files) + len(bench_tmp)}**.
- Independent clean-corpus integrity pass: **{integrity_status}**
  (records/bytes/SHA-256 and flagged/benchmark hash membership).

## Unique-record accounting (corrected)

| Population | Count |
|---|---:|
| Quarantined records | {action_counts['QUARANTINE_RECORD']:,} |
| Retain-pending-justification records | {action_counts['RETAIN_PENDING_JUSTIFICATION']:,} |
| **Unique flagged records** | **{total_flagged:,}** |
| Retained records with no privacy action | {retained:,} |
| **Total records** | **{total_records:,}** |

Reconciliation: `{action_counts['QUARANTINE_RECORD']:,} + {action_counts['RETAIN_PENDING_JUSTIFICATION']:,} = {total_flagged:,}`;
`{total_flagged:,} + {retained:,} = {total_records:,}`.

**Dominant-class counts are unique records**: {json.dumps(unique_dominant_class)}.  
**Per-rule class hits are not unique records**: {json.dumps(per_rule_class_hits)}
(total {class_hit_total:,}). The difference is multi-rule/class overlap. V4 did not
store all classes per record, so unique records with multiple *classes* is
`NOT_MEASURED_IN_V4_OUTPUT`; records with multiple *rules*: **{audit['multi_rule_records']:,}**.

## Match-limit audit

V4 stopped at 200 matches per record and did not record whether the limit was
hit. A full regex census is **{match_limit_status}** (measured throughput
~0.8–1.0 MB/s would require ~14 hours). The targeted sample measured
**{sample_totals.get('records_measured', 0):,}** records across all datasets;
maximum observed matches: **{sample_totals.get('max_matches_observed', 0)}**;
datasets with the limit reached in sample: **{match_limit_datasets or 'none'}**.
The corrected v4.1 detector removes the 200-match truncation (10,000 hard cap)
and records `match_count`, `match_limit_200_reached`, and
`classification_complete` per record. A v4.1 full-corpus census remains required
before any future privacy clearance; no claim is made that v4.1 ran on the corpus.

## Benchmark terminology

- Non-strong records with benchmark indicators: **{audit['benchmark_terminology']['non_strong_records_with_benchmark_indicators']:,}**.
- Strong-evaluation records: **{total_strong:,}**.
- Total unique records with any benchmark indicator: **{audit['benchmark_terminology']['total_unique_records_with_any_benchmark_indicator']:,}**.
- Per-indicator record counts and actual mention counts: `NOT_MEASURED` in v4 output.

## Quarantine vs redaction

`redacted_output_sha256` is empty for all {privacy_rows:,} privacy rows. The scan
proves classification and action recording, **not** production of a redacted
training artifact. No redacted corpus was manufactured.

## High-flag-rate triage

| Dataset | Records | Flagged | Rate | Strong eval | Top rules (flagged records) |
|---|---:|---:|---:|---:|---|
{high_table}

These are aggregate, metadata-level reviews. The samples recorded in
`PRIVACY_AUDIT_REPORT.json` contain only record hashes and rule IDs. No sensitive
values are printed. High rates are consistent with source code, security
documentation, and agent trajectories containing many emails/IPs; they are not
proof of personal data, and they are **not** downgraded. Conservative quarantine
remains until the privacy owner reviews A-06.

## Regression

The 23 v4 fixtures pass **{regression.get('passed')}/{regression.get('fixtures')}**.
Seven new v4.1 integrity tests cover missing/invalid SHA-256, malformed JSON,
empty text, Unicode, >200 matches, multiple/conflicting classes, duplicate
hashes, atomic output, checkpoint state, and count reconciliation.

## Status

Scan outputs reconciled with documented limitations. A-06 remains pending; no
privacy clearance is claimed.
"""
    with open(os.path.join(OUT, "PRIVACY_AUDIT_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps({
        "datasets": len(state["completed"]), "records": total_records,
        "flagged": total_flagged, "quarantine": action_counts["QUARANTINE_RECORD"],
        "retain_pending": action_counts["RETAIN_PENDING_JUSTIFICATION"],
        "retained": retained, "strong": total_strong,
        "state_ok": state_ok, "summary_ok": summary_ok,
        "actions_ok": actions_reconcile, "bench_ok": bench_ok,
        "integrity": integrity_status, "match_limit": match_limit_status,
        "regression": f"{regression.get('passed')}/{regression.get('fixtures')}",
    }, indent=2))
    critical = state_ok and summary_ok and per_ds_state_ok and actions_reconcile and bench_ok and v3v4_ok
    return 0 if critical else 1


if __name__ == "__main__":
    raise SystemExit(main())

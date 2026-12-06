"""Aggregate the v3 privacy/benchmark scan into final deliverables.

Inputs (produced by scan_privacy_benchmark_v3.py):
  audit/privacy_benchmark_scan3_state.json
  staging/privacy3_parts/<dataset>.csv
  staging/bench3_parts/<dataset>.csv

Outputs:
  PII_SCAN_SUMMARY.json
  PII_REDACTION_MANIFEST.csv
  BENCHMARK_EXCLUSION_MANIFEST.csv

No sensitive value is ever read or written: the parts contain only record hashes,
rule ids, classes and actions.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
STATE = os.path.join(ROOT, "audit", "privacy_benchmark_scan3_state.json")
PII_PARTS = os.path.join(ROOT, "staging", "privacy3_parts")
BENCH_PARTS = os.path.join(ROOT, "staging", "bench3_parts")


def load_state():
    return json.load(open(STATE, encoding="utf-8"))


def main():
    state = load_state()
    comp = state["completed"]
    assert len(comp) == 42, f"expected 42 datasets, got {len(comp)}"

    cqa = json.load(open(os.path.join(STAGING, "audit", "content_quality_audit.json"),
                         encoding="utf-8"))
    total_records = cqa["totals"]["records"]
    total_bytes = cqa["totals"]["text_bytes"]

    kw = Counter()
    srule = Counter()
    sclass = Counter()
    action = Counter()
    bench = Counter()
    per = []
    tot_rec = tot_samp = tot_flag = tot_strong = 0
    for rid in sorted(comp):
        d = comp[rid]
        tot_rec += d["records"]
        tot_samp += d["sampled_records"]
        tot_flag += d["flagged_sampled_records"]
        tot_strong += d["strong_eval_records"]
        kw.update(d.get("keyword_rule_record_counts", {}))
        srule.update(d.get("sampled_rule_record_counts", {}))
        sclass.update(d.get("sampled_class_record_counts", {}))
        action.update(d.get("action_counts", {}))
        bench.update(d.get("benchmark_counts", {}))
        per.append(dict(
            dataset_id=rid,
            records=d["records"],
            sampled_records=d["sampled_records"],
            flagged_sampled_records=d["flagged_sampled_records"],
            strong_eval_records=d["strong_eval_records"],
            seconds=d["seconds"],
        ))

    assert tot_rec == total_records, (tot_rec, total_records)

    # Existing full-corpus heuristic hint counts (already executed content audit).
    hints = {k: cqa["totals"][k] for k in (
        "email_records", "ipv4_records", "phone_like_records", "ssn_like_records")}

    summary = {
        "schema": "mink_pii_scan_summary/1",
        "generated_utc": "2026-12-06T15:30:00Z",
        "detector_version": state["detector_version"],
        "status": "COMPLETE_WITH_DOCUMENTED_COVERAGE",
        "coverage": {
            "full_corpus_secret_credential_census": True,
            "full_corpus_benchmark_marker_census": True,
            "contextual_pii_classification": "DETERMINISTIC_SAMPLE",
            "sample_modulus": state["sample_modulus"],
            "sample_fraction": round(1.0 / state["sample_modulus"], 4),
            "always_head_records_per_dataset": state["always_head"],
            "note": ("Secret/credential keyword census and benchmark-marker census cover "
                     "every record. Layered contextual PII classification (email, IPv4, "
                     "phone, SSN, card, secrets) runs on a deterministic content-hash "
                     "sample plus the first 100 records of each dataset."),
        },
        "corpus": {
            "datasets": 42,
            "records": total_records,
            "utf8_bytes": total_bytes,
        },
        "totals": {
            "records_scanned_full_census": tot_rec,
            "records_contextually_classified": tot_samp,
            "contextual_sample_rate": round(tot_samp / tot_rec, 6) if tot_rec else 0,
            "flagged_sampled_records": tot_flag,
            "strong_eval_records": tot_strong,
        },
        "full_corpus_heuristic_hint_counts": hints,
        "full_corpus_secret_keyword_record_counts": dict(kw.most_common()),
        "sampled_rule_record_counts": dict(srule.most_common()),
        "sampled_class_record_counts": dict(sclass.most_common()),
        "sampled_action_counts": dict(action.most_common()),
        "benchmark_indicator_counts": dict(bench.most_common()),
        "per_dataset": per,
        "limitations": [
            "Contextual PII classification is a 5% deterministic sample, not every record.",
            "Email/IPv4/phone/SSN total hints are heuristic substring counts from the content audit.",
            "No sensitive value is stored; only record hashes, rule ids and classes.",
            "Detector is heuristic; human privacy approval is required.",
        ],
    }
    with open(os.path.join(ROOT, "PII_SCAN_SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    # ---- PII redaction/quarantine manifest
    out_pii = os.path.join(ROOT, "PII_REDACTION_MANIFEST.csv")
    wrote_header = False
    count = 0
    with open(out_pii, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        for p in sorted(glob.glob(os.path.join(PII_PARTS, "*.csv"))):
            with open(p, encoding="utf-8", newline="") as fi:
                r = csv.reader(fi)
                header = next(r)
                if not wrote_header:
                    w.writerow(header)
                    wrote_header = True
                for row in r:
                    if row:
                        w.writerow(row)
                        count += 1

    # ---- benchmark exclusion manifest
    out_bench = os.path.join(ROOT, "BENCHMARK_EXCLUSION_MANIFEST.csv")
    wrote_header = False
    bcount = 0
    with open(out_bench, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        for p in sorted(glob.glob(os.path.join(BENCH_PARTS, "*.csv"))):
            with open(p, encoding="utf-8", newline="") as fi:
                r = csv.reader(fi)
                header = next(r)
                if not wrote_header:
                    w.writerow(header)
                    wrote_header = True
                for row in r:
                    if row:
                        w.writerow(row)
                        bcount += 1

    print(json.dumps({
        "datasets": len(comp), "records": tot_rec,
        "sampled": tot_samp, "flagged_sampled": tot_flag,
        "strong_eval": tot_strong,
        "pii_manifest_rows": count,
        "benchmark_manifest_rows": bcount,
    }, indent=2))


if __name__ == "__main__":
    main()

"""Verify reproduced filters against published Mission C evidence.

Compares rebuilt staged outputs and manifests byte-for-byte with the published
closeout, records leak-test status, and emits an exclusion manifest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
NEW = os.path.join(W, "licensing", "staging")
OLDS = os.path.join(OLD, "staging")
AUD = os.path.join(W, "licensing", "audit")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    old_audit = {
        "local_001": json.load(open(os.path.join(OLD, "audit", "local_001_filter.json"), encoding="utf-8")),
        "low_006": json.load(open(os.path.join(OLD, "audit", "low_006_filter.json"), encoding="utf-8")),
        "sci_021": json.load(open(os.path.join(OLD, "audit", "sci_021_filter.json"), encoding="utf-8")),
    }
    new_audit = {
        "local_001": json.load(open(os.path.join(AUD, "local_001_filter.json"), encoding="utf-8")),
        "low_006": json.load(open(os.path.join(AUD, "low_006_filter.json"), encoding="utf-8")),
        "sci_021": json.load(open(os.path.join(AUD, "sci_021_filter.json"), encoding="utf-8")),
    }
    compare = []
    files = ["LOCAL-001.filtered.clean.jsonl.gz", "LOCAL-001.component_manifest.csv",
             "LOW-006.filtered.clean.jsonl.gz", "LOW-006.per_row_license_manifest.csv",
             "SCI-021.filtered.clean.jsonl.gz", "SCI-021.component_manifest.csv"]
    for f in files:
        a, b = os.path.join(OLDS, f), os.path.join(NEW, f)
        ha, hb = (sha(a) if os.path.exists(a) else None), (sha(b) if os.path.exists(b) else None)
        compare.append({"file": f, "published_sha256": ha, "reproduced_sha256": hb,
                        "identical": ha == hb})
    # notice pack
    for f in ["PDEBench-LICENSE.txt", "ATTRIBUTION.md"]:
        a = os.path.join(OLDS, "SCI-021_notice_pack", f)
        b = os.path.join(NEW, "SCI-021_notice_pack", f)
        compare.append({"file": "SCI-021_notice_pack/" + f,
                        "published_sha256": sha(a) if os.path.exists(a) else None,
                        "reproduced_sha256": sha(b) if os.path.exists(b) else None,
                        "identical": os.path.exists(a) and os.path.exists(b) and sha(a) == sha(b)})

    # Exclusion manifest
    rows = []
    lcomp = list(csv.DictReader(open(os.path.join(NEW, "LOCAL-001.component_manifest.csv"), encoding="utf-8")))
    for r in lcomp:
        if r["action"] == "EXCLUDE_GPL_COMPONENT":
            rows.append({"source_id": "MINK-LOCAL-001", "exclusion_type": "component",
                         "item_id": r["component"], "sha256": r["sha256"], "bytes": r["bytes"],
                         "license": r["declared_license"], "action": r["action"],
                         "reason": r["reason"]})
    lrow = list(csv.DictReader(open(os.path.join(NEW, "LOW-006.per_row_license_manifest.csv"), encoding="utf-8")))
    for r in lrow:
        if r["action"] == "EXCLUDED_LICENSE":
            rows.append({"source_id": "MINK-LOW-006", "exclusion_type": "record",
                         "item_id": r["sha256"], "sha256": r["sha256"], "bytes": r["bytes_utf8"],
                         "license": r["spdx_license"], "action": r["action"],
                         "reason": r["reason"]})
    scomp = list(csv.DictReader(open(os.path.join(NEW, "SCI-021.component_manifest.csv"), encoding="utf-8")))
    for r in scomp:
        if r["action"] in ("EXCLUDE_NONCOMMERCIAL", "EXCLUDE_LICENSE_TEXT", "EXCLUDE_UNMAPPED"):
            rows.append({"source_id": "MINK-SCI-021", "exclusion_type": "record",
                         "item_id": r["source_entry"] or r["original_sha256"],
                         "sha256": r["original_sha256"], "bytes": r["bytes_utf8"],
                         "license": r["license_category"], "action": r["action"],
                         "reason": r["reason"]})
    out = os.path.join(W, "licensing", "LICENSING_EXCLUSION_MANIFEST.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "exclusion_type", "item_id", "sha256",
                                          "bytes", "license", "action", "reason"])
        w.writeheader()
        w.writerows(rows)

    verification = {
        "schema": "mink_filter_verification/1",
        "published_closeout": OLD,
        "reproduced_in": NEW,
        "byte_identical_files": compare,
        "all_identical": all(c["identical"] for c in compare),
        "leak_tests": {k: {"pass": v["leak_test_pass"], "matches": v["leak_test_matches"]}
                       for k, v in new_audit.items()},
        "results": new_audit,
        "published_results": old_audit,
        "exclusion_rows": len(rows),
        "exclusions_by_source": {s: sum(1 for r in rows if r["source_id"] == s)
                                 for s in ("MINK-LOCAL-001", "MINK-LOW-006", "MINK-SCI-021")},
    }
    with open(os.path.join(W, "licensing", "FILTER_VERIFICATION.json"), "w", encoding="utf-8") as f:
        json.dump(verification, f, indent=2)
        f.write("\n")
    print(json.dumps({
        "all_identical": verification["all_identical"],
        "files": len(compare),
        "differences": [c for c in compare if not c["identical"]],
        "leak_tests_pass": all(v["leak_test_pass"] for v in new_audit.values()),
        "exclusion_rows": len(rows),
        "by_source": verification["exclusions_by_source"],
    }, indent=2))


if __name__ == "__main__":
    main()

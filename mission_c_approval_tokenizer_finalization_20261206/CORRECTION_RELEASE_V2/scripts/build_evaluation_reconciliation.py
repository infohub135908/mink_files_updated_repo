"""Build the reconciled evaluation reservation union and manifest V2.

Primary inputs:
  evaluation/CORPUS_CONTAMINATION_MANIFEST.csv   (v3, 7,257 strong-eval records)
  evaluation/BENCHMARK_EXCLUSION_MANIFEST.csv   (v4, 6,903 strong-eval records)
  privacy/bench4_parts/*.csv                    (current v4 detector output)
  evaluation/MINK_EVALUATION_MANIFEST.json       (provisional suite descriptions)

The union is conservative: every v3 reservation is retained, including the 354
records not re-detected by v4. No reservation is released.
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
EVAL = os.path.join(W, "evaluation")
OUT = os.path.join(V2, "evaluation")
PRIV = os.path.join(W, "privacy")
BENCH = os.path.join(PRIV, "bench4_parts")
V3 = os.path.join(EVAL, "CORPUS_CONTAMINATION_MANIFEST.csv")
V4 = os.path.join(EVAL, "BENCHMARK_EXCLUSION_MANIFEST.csv")
ORIG_MANIFEST = os.path.join(EVAL, "MINK_EVALUATION_MANIFEST.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(path: str) -> dict[str, dict]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            h = r["original_sha256"]
            if h in out:
                raise SystemExit(f"duplicate hash in {path}: {h}")
            out[h] = r
    return out


def main() -> int:
    t0 = time.time()
    v3 = load_rows(V3)
    v4 = load_rows(V4)
    s3, s4 = set(v3), set(v4)
    if len(v3) != 7257 or len(v4) != 6903:
        raise SystemExit(f"unexpected row counts v3={len(v3)} v4={len(v4)}")
    if not s4 <= s3:
        raise SystemExit("V4 is not a subset of V3")
    v3_only = s3 - s4
    v4_only = s4 - s3
    union = s3 | s4
    if len(union) != 7257 or len(v3_only) != 354 or v4_only:
        raise SystemExit(f"set relationship failed: union={len(union)} v3only={len(v3_only)} v4only={len(v4_only)}")

    # Verify the v4 CSV is exactly the current bench-part output.
    bench_hashes: Counter[str] = Counter()
    bench_by_ds: Counter[str] = Counter()
    for fn in sorted(os.listdir(BENCH)):
        if not fn.endswith(".csv"):
            continue
        ds = fn[:-4]
        with open(os.path.join(BENCH, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                bench_hashes[r["original_sha256"]] += 1
                bench_by_ds[ds] += 1
    if set(bench_hashes) != s4 or any(v != 1 for v in bench_hashes.values()):
        raise SystemExit("bench4_parts does not equal the v4 CSV hash set")
    if sum(bench_by_ds.values()) != 6903:
        raise SystemExit("bench4_parts row total != 6903")

    per_ds_v3: Counter[str] = Counter(r["record_id"] for r in v3.values())
    per_ds_v4: Counter[str] = Counter(r["record_id"] for r in v4.values())
    per_ds_union: Counter[str] = Counter()
    union_rows = []
    for h in sorted(union):
        r3, r4 = v3.get(h), v4.get(h)
        ds = (r3 or r4)["record_id"]
        per_ds_union[ds] += 1
        if r3 and r4:
            presence = "V3_AND_V4"
            versions = "mink-privacy-scan-3.0.0;mink-privacy-scan-4.0.0"
            ind3, ind4 = r3["indicators"], r4["indicators"]
            act3, act4 = r3["action"], r4["action"]
        elif r3:
            presence = "V3_ONLY"
            versions = "mink-privacy-scan-3.0.0"
            ind3, ind4 = r3["indicators"], ""
            act3, act4 = r3["action"], ""
        else:
            presence = "V4_ONLY"
            versions = "mink-privacy-scan-4.0.0"
            ind3, ind4 = "", r4["indicators"]
            act3, act4 = "", r4["action"]
        union_rows.append({
            "record_id": ds,
            "original_sha256": h,
            "detector_versions": versions,
            "indicators_v3": ind3,
            "indicators_v4": ind4,
            "presence": presence,
            "original_action_v3": act3,
            "original_action_v4": act4,
            "reservation_status": "RESERVED_HELD",
            "reason": "Strong-evaluation record reserved by v3 and/or v4 detector; release requires A-07 benchmark-owner decision.",
            "human_review_status": "PENDING_A07",
        })

    union_path = os.path.join(OUT, "EVALUATION_RESERVATION_UNION.csv")
    fields = ["record_id", "original_sha256", "detector_versions", "indicators_v3",
              "indicators_v4", "presence", "original_action_v3", "original_action_v4",
              "reservation_status", "reason", "human_review_status"]
    with open(union_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(union_rows)

    # Load the provisional manifest and correct the counts/scopes in V2.
    orig = json.load(open(ORIG_MANIFEST, encoding="utf-8"))
    manifest = json.loads(json.dumps(orig))
    manifest["schema"] = "mink_evaluation_manifest/2"
    manifest["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["supersedes"] = {
        "path": os.path.relpath(ORIG_MANIFEST, W).replace("\\", "/"),
        "sha256": sha256_file(ORIG_MANIFEST),
        "note": "Original provisional manifest retained unchanged as historical evidence.",
    }
    manifest["status"] = "PROVISIONAL_PENDING_HUMAN_APPROVAL"
    manifest["authoritative"] = False
    manifest["corpus"] = {
        "datasets": 42,
        "records": 6973883,
        "strong_eval_records_v3": 7257,
        "strong_eval_records_v4": 6903,
        "benchmark_indicator_non_strong_records_v4": 113091,
        "strong_eval_union_records": 7257,
        "v3_only_records": 354,
        "v4_only_records": 0,
        "strong_eval_by_dataset_v3": dict(sorted(per_ds_v3.items())),
        "strong_eval_by_dataset_v4": dict(sorted(per_ds_v4.items())),
        "strong_eval_by_dataset_union": dict(sorted(per_ds_union.items())),
    }
    manifest["reservation_union"] = {
        "path": "CORRECTION_RELEASE_V2/evaluation/EVALUATION_RESERVATION_UNION.csv",
        "sha256": sha256_file(union_path),
        "rows": len(union_rows),
        "v3_only": len(v3_only),
        "v4_only": len(v4_only),
        "policy": "CONSERVATIVE_UNION_NO_AUTOMATIC_RELEASE",
    }
    manifest["source_manifests"] = {
        "v3": {"path": V3, "sha256": sha256_file(V3), "rows": len(v3),
               "detector_version": "mink-privacy-scan-3.0.0"},
        "v4": {"path": V4, "sha256": sha256_file(V4), "rows": len(v4),
               "detector_version": "mink-privacy-scan-4.0.0"},
    }
    # Correct the suite entries that used mixed/stale counts.
    for suite in manifest["suites"]:
        eid = suite["evaluation_id"]
        if eid == "EVAL-001":
            suite["task_count"] = 32079
            suite["parquet_rows_verified"] = 32079
            suite["all_source_hashes_verified"] = True
            suite["task_level_extraction_status"] = "NOT_PERFORMED"
            suite["reservation_policy"] = "DATASET_LEVEL_UNTIL_SPLIT_BOUNDARY_ESTABLISHED"
        elif eid == "EVAL-002":
            suite["task_count"] = 100
            suite["parquet_rows_verified"] = 100
            suite["all_source_hashes_verified"] = True
            suite["reservation_policy"] = "SPLIT_LEVEL"
        elif eid == "EVAL-003":
            suite["status"] = "TOKENIZER_EVAL_ONLY"
            suite["lm_benchmark"] = False
        elif eid == "EVAL-004":
            suite["task_count"] = per_ds_union.get("MINK-AG-004", 0)
            suite["strong_eval_records_union"] = per_ds_union.get("MINK-AG-004", 0)
            suite["parquet_rows_verified"] = 6666
            suite["all_source_hashes_verified"] = True
            suite["reservation_policy"] = "RECORD_LEVEL_CONSERVATIVE_UNION"
        elif eid == "EVAL-005":
            suite["task_count"] = per_ds_union.get("MINK-AG-002", 0)
            suite["strong_eval_records_union"] = per_ds_union.get("MINK-AG-002", 0)
            suite["reservation_policy"] = "RECORD_LEVEL_CONSERVATIVE_UNION"
        elif eid == "EVAL-006":
            suite["task_count"] = per_ds_union.get("MINK-AG-003", 0)
            suite["strong_eval_records_union"] = per_ds_union.get("MINK-AG-003", 0)
            suite["parquet_rows_verified"] = 80036
            suite["all_source_hashes_verified"] = True
            suite["reservation_policy"] = "RECORD_LEVEL_CONSERVATIVE_UNION"
        elif eid == "EVAL-007":
            suite["name"] = "Reserved strong-eval SHA hold-list (conservative V3 union V4)"
            suite["task_count"] = len(union_rows)
            suite["files"] = [{
                "path": union_path,
                "bytes": os.path.getsize(union_path),
                "sha256": sha256_file(union_path),
                "hash_note": "Conservative union of v3 and v4 strong-eval reservations.",
            }]
            suite["confidence_note"] = ("Hash-only union; 6,903 detected by v4, 354 v3-only "
                                        "historical reservations retained. Contains no prompts/answers.")
            suite["reservation_policy"] = "RECORD_LEVEL_CONSERVATIVE_UNION"
    manifest["matching_methods_available"] = [
        "exact_sha256",
        "record_hash_hold_list",
        "benchmark_marker_substring",
    ]
    manifest["matching_methods_blocked"] = [
        "normalized_text",
        "task_id_join",
        "reference_solution",
        "near_duplicate",
        "semantic",
    ]
    manifest["decontamination_status"] = {
        "exact_sha256": "VERIFIED",
        "record_hash_hold_list": "VERIFIED_UNION_7257",
        "benchmark_marker_substring": "HEURISTIC_ONLY",
        "normalized_text": "NOT_IMPLEMENTED",
        "task_id_join": "NOT_IMPLEMENTED",
        "reference_solution": "NOT_IMPLEMENTED",
        "near_duplicate": "NOT_IMPLEMENTED",
        "semantic": "NOT_IMPLEMENTED",
        "complete_decontamination_certified": False,
    }
    manifest["blocked_reason"] = (
        "No authoritative MINK evaluation suite has been confirmed by the benchmark owner. "
        "The 7,257-record reservation is a conservative hash hold-list, not a task benchmark; "
        "near-duplicate, semantic and task-level decontamination are not implemented."
    )
    manifest_path = os.path.join(OUT, "MINK_EVALUATION_MANIFEST_V2.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    report = {
        "schema": "mink_evaluation_reconciliation/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v3_rows": len(v3),
        "v4_rows": len(v4),
        "intersection_rows": len(s3 & s4),
        "v3_only_rows": len(v3_only),
        "v4_only_rows": len(v4_only),
        "union_rows": len(union_rows),
        "v4_subset_of_v3": s4 <= s3,
        "per_dataset": {
            ds: {"v3": per_ds_v3.get(ds, 0), "v4": per_ds_v4.get(ds, 0),
                 "union": per_ds_union.get(ds, 0)}
            for ds in sorted(set(per_ds_v3) | set(per_ds_v4) | set(per_ds_union))
        },
        "source_manifests": manifest["source_manifests"],
        "reservation_union": manifest["reservation_union"],
        "manifest_v2": {"path": manifest_path, "sha256": sha256_file(manifest_path)},
        "suites": {
            s["evaluation_id"]: {
                "status": s["status"],
                "task_count": s.get("task_count"),
                "reservation_policy": s.get("reservation_policy"),
                "human_confirmation_required": s.get("required_human_confirmation"),
            }
            for s in manifest["suites"]
        },
        "decontamination_status": manifest["decontamination_status"],
        "status": "RECONCILED_PENDING_A07",
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    json_path = os.path.join(OUT, "EVALUATION_RECONCILIATION.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    md = f"""# MINK Evaluation Reconciliation (Correction Release V2)

Generated: `{report['generated_utc']}`

## Set reconciliation

| Metric | Count |
|---|---:|
| V3 strong-evaluation reservations | {len(v3):,} |
| V4 strong-evaluation records | {len(v4):,} |
| V3 ∩ V4 | {len(s3 & s4):,} |
| V3-only historical reservations | {len(v3_only):,} |
| V4-only records | {len(v4_only):,} |
| Conservative union held | {len(union_rows):,} |

**Relationship verified:** `V4 ⊆ V3`; `V3 ∪ V4 = 7,257`; `V3-only = 354`.

The 354 v3-only records are retained as historical reservations. They are not
silently released. No v4-only records exist.

## Source evidence

| Manifest | Rows | SHA-256 | Detector |
|---|---:|---|---|
| V3 `CORPUS_CONTAMINATION_MANIFEST.csv` | {len(v3):,} | `{manifest['source_manifests']['v3']['sha256']}` | 3.0.0 |
| V4 `BENCHMARK_EXCLUSION_MANIFEST.csv` | {len(v4):,} | `{manifest['source_manifests']['v4']['sha256']}` | 4.0.0 |
| Union `EVALUATION_RESERVATION_UNION.csv` | {len(union_rows):,} | `{manifest['reservation_union']['sha256']}` | 3.0.0 + 4.0.0 |

## Evaluation scopes

- **EVAL-001 (SWE-rebench-V2, AG-005):** 32,079 parquet tasks verified by row
  count and source hash. Task-level carving is **NOT PERFORMED**; the full source
  dataset stays reserved at dataset level until its split boundary is established.
- **EVAL-002 (NuminaMath-CoT test split):** 100 test rows and source hash verified.
  The test split is reserved at split level. Exact content-overlap testing is
  limited (see reconciliation JSON); no automatic removal of training records.
- **EVAL-003 (Tokenizer B.3):** `TOKENIZER_EVAL_ONLY`; not a language-model benchmark.
- **EVAL-004 (Longtail-SWE, AG-004):** 6,666 parquet rows; {per_ds_union.get('MINK-AG-004', 0):,}
  conservative strong-eval reservations. Eval-shaped, not confirmed held-out tasks.
- **EVAL-005 (SWE-rebench-openhands, AG-002):** {per_ds_union.get('MINK-AG-002', 0):,}
  conservative reservations (449 v3, 177 v4).
- **EVAL-006 (SWE-agent, AG-003):** {per_ds_union.get('MINK-AG-003', 0):,} conservative
  reservations (55 v3, 35 v4); 80,036 parquet rows verified.
- **EVAL-007 (hash hold-list):** conservative 7,257-record union; a reservation
  list, not a standalone task benchmark.

## Decontamination limits

Available and verified: exact SHA-256, record-hash hold-list, benchmark-marker
substring. Not implemented: normalized-text matching, task-ID joins, reference-
solution matching, near-duplicate detection, semantic matching. Complete
decontamination is **not certified**. A-07 remains pending until the benchmark
owner confirms suites and exclusion scopes.
"""
    with open(os.path.join(OUT, "EVALUATION_RECONCILIATION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps({
        "v3": len(v3), "v4": len(v4), "intersection": len(s3 & s4),
        "v3_only": len(v3_only), "union": len(union_rows),
        "manifest": manifest_path, "elapsed": report["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

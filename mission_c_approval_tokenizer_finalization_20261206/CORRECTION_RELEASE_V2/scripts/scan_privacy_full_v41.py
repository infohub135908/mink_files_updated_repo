"""Full-corpus privacy + benchmark scan, detector v4.1.0 (corrected integrity).

Fixes v4.0 accounting defects:
  * physical lines, parsed records, malformed JSON, missing/invalid/mismatched
    SHA-256, rid mismatches, empty text and duplicate hashes are tracked
    separately and never silently disappear;
  * the 200-match threshold is measured, not used to truncate classification;
    classification continues to a 10,000-match hard cap;
  * unique dominant privacy classes and per-rule class hits are separated;
  * benchmark rows distinguish STRONG_EVAL_RECORD from
    BENCHMARK_INDICATOR_NON_STRONG, enabling per-indicator counts;
  * atomic per-dataset outputs and resumable state.

This scanner has NOT been run on the full corpus in this release. The v4.0 scan
remains the historical full-corpus evidence. Run v4.1 with:
    python scan_privacy_full_v41.py --workspace <dir> --clean-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mink_detectors_v41 as det  # noqa: E402

DEFAULT_WORKSPACE = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
DEFAULT_CLEAN = r"D:\mink_mission_staging\clean"
CHECKPOINT_EVERY = 50000
HEX = set("0123456789abcdef")


def load_state(path: str, detector_version: str):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        if state.get("detector_version") != detector_version:
            raise SystemExit(
                f"state detector {state.get('detector_version')} != {detector_version}")
        return state
    return {
        "completed": {},
        "detector_version": detector_version,
        "mode": "FULL_CORPUS_CONTEXTUAL_INTEGRITY",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def save_state(path: str, state: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def verify_hash(sha: str, text: str) -> tuple[str, str | None, int]:
    """Return integrity status, recomputed hash, and UTF-8 byte length."""
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        return "TEXT_ENCODE_ERROR", None, 0
    calc = hashlib.sha256(data).hexdigest()
    if not sha:
        return "SHA_MISSING", None, len(data)
    if len(sha) != 64 or any(c not in HEX for c in sha):
        return "SHA_INVALID", None, len(data)
    return ("VERIFIED" if calc == sha else "SHA_MISMATCH"), calc, len(data)


def process_dataset(rid: str, fname: str, clean_dir: str, parts_dir: str,
                    bench_dir: str, state: dict, state_path: str,
                    limit_records: int = 0) -> dict:
    t0 = time.time()
    pii_path = os.path.join(parts_dir, rid + ".csv")
    bench_path = os.path.join(bench_dir, rid + ".csv")
    tmp_pii, tmp_bench = pii_path + ".tmp", bench_path + ".tmp"
    counts = Counter()
    rule_hits = Counter()
    class_hits = Counter()
    dominant_classes = Counter()
    action_counts = Counter()
    bench_counts = Counter()
    seen_hashes: set[str] = set()

    with gzip.open(os.path.join(clean_dir, fname), "rt", encoding="utf-8",
                   errors="replace") as fin, \
            open(tmp_pii, "w", encoding="utf-8", newline="") as fp, \
            open(tmp_bench, "w", encoding="utf-8", newline="") as fb:
        wp, wb = csv.writer(fp), csv.writer(fb)
        wp.writerow(["record_id", "original_sha256", "integrity_status", "rule_ids",
                     "privacy_class", "class_hits", "action", "detector_version",
                     "coverage", "match_count", "match_limit_200_reached",
                     "classification_complete", "redacted_output_sha256"])
        wb.writerow(["record_id", "original_sha256", "integrity_status", "indicators",
                     "match_strength", "action", "detector_version", "match_count"])
        for line in fin:
            if limit_records and counts["physical_lines"] >= limit_records:
                break
            counts["physical_lines"] += 1
            if not line.strip():
                counts["blank_lines"] += 1
                continue
            try:
                obj = json.loads(line)
            except Exception:
                counts["malformed_json"] += 1
                continue
            if not isinstance(obj, dict):
                counts["malformed_json"] += 1
                continue
            counts["parsed_records"] += 1
            rid_value = obj.get("rid")
            sha = obj.get("sha256") or ""
            text = obj.get("text")
            if rid_value is None or "sha256" not in obj or text is None:
                counts["missing_required_fields"] += 1
            if rid_value is None:
                counts["missing_rid"] += 1
            elif rid_value != rid:
                counts["rid_mismatch"] += 1
            if text is None:
                counts["missing_text"] += 1
                text = ""
            elif not text:
                counts["empty_text"] += 1
            status, calc, nbytes = verify_hash(sha, text)
            counts[status.lower()] += 1
            counts["records_scanned"] += 1
            counts["text_bytes"] += nbytes
            if sha:
                if sha in seen_hashes:
                    counts["duplicate_hashes"] += 1
                else:
                    seen_hashes.add(sha)

            classes, inds, strong, meta = det.scan_record_ex(text)
            for rule, cls in classes.items():
                rule_hits[rule] += 1
                class_hits[f"{rule}:{cls}"] += 1
            overall, action, rules = det.record_action(classes)
            if overall:
                dominant_classes[overall] += 1
            if meta["match_limit_200_reached"]:
                counts["match_limit_200_records"] += 1
            if not meta["classification_complete"]:
                counts["classification_incomplete_records"] += 1

            if action and action != "RETAIN":
                counts["flagged_records"] += 1
                action_counts[action] += 1
                wp.writerow([rid, sha, status, rules, overall, ";".join(
                    f"{k}={v}" for k, v in sorted(classes.items())), action,
                    det.DETECTOR_VERSION, "FULL_CORPUS_CONTEXT_INTEGRITY",
                    meta["match_count"], meta["match_limit_200_reached"],
                    meta["classification_complete"], ""])
            if strong:
                counts["strong_eval_records"] += 1
                bench_counts["STRONG_EVAL_RECORD"] += 1
                wb.writerow([rid, sha, status, ";".join(sorted(inds)),
                             "STRONG_EVAL_RECORD", "HOLD_FOR_EVAL_REVIEW",
                             det.DETECTOR_VERSION, meta["match_count"]])
            elif inds:
                counts["non_strong_benchmark_indicator_records"] += 1
                bench_counts["BENCHMARK_INDICATOR_NON_STRONG"] += 1
                wb.writerow([rid, sha, status, ";".join(sorted(inds)),
                             "BENCHMARK_INDICATOR_NON_STRONG", "NO_ACTION",
                             det.DETECTOR_VERSION, meta["match_count"]])

    os.replace(tmp_pii, pii_path)
    os.replace(tmp_bench, bench_path)
    result = {
        "records": counts["physical_lines"],
        "parsed_records": counts["parsed_records"],
        "records_scanned": counts["records_scanned"],
        "flagged_records": counts["flagged_records"],
        "strong_eval_records": counts["strong_eval_records"],
        "non_strong_benchmark_indicator_records": counts["non_strong_benchmark_indicator_records"],
        "malformed_json": counts["malformed_json"],
        "blank_lines": counts["blank_lines"],
        "missing_required_fields": counts["missing_required_fields"],
        "missing_rid": counts["missing_rid"],
        "rid_mismatch": counts["rid_mismatch"],
        "missing_text": counts["missing_text"],
        "empty_text": counts["empty_text"],
        "sha_missing": counts["sha_missing"],
        "sha_invalid": counts["sha_invalid"],
        "sha_mismatch": counts["sha_mismatch"],
        "text_encode_error": counts["text_encode_error"],
        "duplicate_hashes": counts["duplicate_hashes"],
        "text_bytes": counts["text_bytes"],
        "match_limit_200_records": counts["match_limit_200_records"],
        "classification_incomplete_records": counts["classification_incomplete_records"],
        "rule_hits": dict(rule_hits),
        "class_hits": dict(class_hits),
        "dominant_class_records": dict(dominant_classes),
        "action_counts": dict(action_counts),
        "benchmark_counts": dict(bench_counts),
        "coverage": "FULL_CORPUS_CONTEXT_INTEGRITY",
        "seconds": round(time.time() - t0, 1),
    }
    state["completed"][rid] = result
    save_state(state_path, state)
    print(f"DONE {rid} records={result['records']} flagged={result['flagged_records']} "
          f"strong={result['strong_eval_records']} malformed={result['malformed_json']} "
          f"sha_missing={result['sha_missing']} sec={result['seconds']}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--clean-dir", default=DEFAULT_CLEAN)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-datasets", type=int, default=0)
    ap.add_argument("--limit-records", type=int, default=0)
    ap.add_argument("--order", default="size", choices=["size", "name"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    priv = os.path.join(args.workspace, "privacy41")
    parts = os.path.join(priv, "privacy_parts")
    bench = os.path.join(priv, "bench_parts")
    state_path = os.path.join(priv, "privacy_scan41_state.json")
    os.makedirs(parts, exist_ok=True)
    os.makedirs(bench, exist_ok=True)
    state = load_state(state_path, det.DETECTOR_VERSION)

    files = sorted(f for f in os.listdir(args.clean_dir) if f.endswith(".clean.jsonl.gz"))
    if args.order == "size":
        files.sort(key=lambda f: os.path.getsize(os.path.join(args.clean_dir, f)))
    if args.only:
        only = set(args.only)
        files = [f for f in files if f.split(".clean.jsonl.gz")[0] in only]
    n = 0
    for fname in files:
        rid = fname.split(".clean.jsonl.gz")[0]
        if rid in state["completed"] and not args.force:
            if os.path.exists(os.path.join(parts, rid + ".csv")) and \
                    os.path.exists(os.path.join(bench, rid + ".csv")):
                print(f"SKIP {rid}", flush=True)
                continue
        process_dataset(rid, fname, args.clean_dir, parts, bench, state,
                        state_path, args.limit_records)
        n += 1
        if args.max_datasets and n >= args.max_datasets:
            break
    print("SCAN_COMPLETE" if len(state["completed"]) == 42 else
          f"SCAN_PARTIAL completed={len(state['completed'])}/42", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

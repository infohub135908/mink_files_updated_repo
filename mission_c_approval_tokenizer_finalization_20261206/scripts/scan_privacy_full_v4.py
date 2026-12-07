"""Full-corpus contextual privacy + benchmark scan (v4).

Every retained record is contextually classified (not a sample). Streaming,
per-dataset checkpoint, atomic writes, bounded memory (one record at a time).

Outputs under the isolated finalization workspace:
  privacy/privacy4_parts/<DATASET>.csv
  privacy/bench4_parts/<DATASET>.csv
  privacy/privacy_scan4_state.json

Never stores a sensitive value: record hash + rule ids + class + action only.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from collections import Counter

import mink_detectors as det

CLEAN = r"D:\mink_mission_staging\clean"
W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
PRIV = os.path.join(W, "privacy")
PARTS = os.path.join(PRIV, "privacy4_parts")
BENCH = os.path.join(PRIV, "bench4_parts")
STATE = os.path.join(PRIV, "privacy_scan4_state.json")
os.makedirs(PARTS, exist_ok=True)
os.makedirs(BENCH, exist_ok=True)

CHECKPOINT_EVERY = 50000


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"completed": {}, "detector_version": det.DETECTOR_VERSION,
            "mode": "FULL_CORPUS_CONTEXTUAL",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def process(rid, fname, state):
    t0 = time.time()
    pii_path = os.path.join(PARTS, rid + ".csv")
    bench_path = os.path.join(BENCH, rid + ".csv")
    tmp_pii, tmp_bench = pii_path + ".tmp", bench_path + ".tmp"
    rule_counts = Counter()
    class_counts = Counter()
    action_counts = Counter()
    bench_counts = Counter()
    records = flagged = strong = 0
    with gzip.open(os.path.join(CLEAN, fname), "rt", encoding="utf-8", errors="replace") as fin, \
            open(tmp_pii, "w", encoding="utf-8", newline="") as fp, \
            open(tmp_bench, "w", encoding="utf-8", newline="") as fb:
        wp, wb = csv.writer(fp), csv.writer(fb)
        wp.writerow(["record_id", "original_sha256", "rule_ids", "privacy_class",
                     "action", "detector_version", "coverage", "redacted_output_sha256"])
        wb.writerow(["record_id", "original_sha256", "indicators", "match_strength",
                     "action", "detector_version"])
        for line in fin:
            records += 1
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = obj.get("text") or ""
            sha = obj.get("sha256") or ""
            classes, inds, is_strong = det.scan_record(text)
            for rule, cls in classes.items():
                rule_counts[rule] += 1
                class_counts[cls] += 1
            overall, action, rules = det.record_action(classes)
            if action and action != "RETAIN":
                action_counts[action] += 1
                flagged += 1
                wp.writerow([rid, sha, rules, overall, action, det.DETECTOR_VERSION,
                             "FULL_CORPUS_CONTEXT", ""])
            if is_strong:
                strong += 1
                bench_counts["STRONG_EVAL_RECORD"] += 1
                wb.writerow([rid, sha, ";".join(sorted(inds)), "STRONG_EVAL_RECORD",
                             "HOLD_FOR_EVAL_REVIEW", det.DETECTOR_VERSION])
            elif inds:
                bench_counts["BENCHMARK_MENTION"] += 1
    os.replace(tmp_pii, pii_path)
    os.replace(tmp_bench, bench_path)
    state["completed"][rid] = {
        "records": records,
        "flagged_records": flagged,
        "strong_eval_records": strong,
        "rule_record_counts": dict(rule_counts),
        "class_record_counts": dict(class_counts),
        "action_counts": dict(action_counts),
        "benchmark_counts": dict(bench_counts),
        "coverage": "FULL_CORPUS_CONTEXT",
        "seconds": round(time.time() - t0, 1),
    }
    save_state(state)
    print(f"DONE {rid} records={records} flagged={flagged} strong={strong} "
          f"sec={time.time()-t0:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-datasets", type=int, default=0)
    ap.add_argument("--order", default="size", choices=["size", "name"])
    args = ap.parse_args()
    state = load_state()
    files = sorted(f for f in os.listdir(CLEAN) if f.endswith(".clean.jsonl.gz"))
    if args.order == "size":
        files.sort(key=lambda f: os.path.getsize(os.path.join(CLEAN, f)))
    if args.only:
        only = set(args.only)
        files = [f for f in files if f.split(".clean.jsonl.gz")[0] in only]
    n = 0
    for fname in files:
        rid = fname.split(".clean.jsonl.gz")[0]
        if rid in state["completed"]:
            print(f"SKIP {rid}", flush=True)
            continue
        process(rid, fname, state)
        n += 1
        if args.max_datasets and n >= args.max_datasets:
            break
    print("SCAN_COMPLETE" if len(state["completed"]) == 42 else
          f"SCAN_PARTIAL completed={len(state['completed'])}/42", flush=True)


if __name__ == "__main__":
    main()

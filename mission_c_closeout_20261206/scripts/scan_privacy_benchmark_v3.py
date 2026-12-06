"""Resource-bounded privacy + benchmark scan (v3).

Design:
  * Full corpus (every record): fast keyword census (no regex) for secret
    categories and benchmark markers, plus complete substring detection of
    strong SWE-bench-style task markers.
  * Deterministic 5% content-hash sample (plus the first 100 records per
    dataset): full layered regex classification with placeholder and
    code-context handling.
  * Email / IPv4 / phone / SSN full-corpus hint counts are taken from the
    already executed full-corpus content audit.

Never records a sensitive value. Read-only over promoted clean outputs.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import time
from collections import Counter

import scan_privacy_benchmark as base
import scan_privacy_benchmark_v2 as v2

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
AUDIT = os.path.join(ROOT, "audit")
PARTS = os.path.join(ROOT, "staging", "privacy3_parts")
BENCH_PARTS = os.path.join(ROOT, "staging", "bench3_parts")
STATE = os.path.join(AUDIT, "privacy_benchmark_scan3_state.json")
os.makedirs(AUDIT, exist_ok=True)
os.makedirs(PARTS, exist_ok=True)
os.makedirs(BENCH_PARTS, exist_ok=True)

DETECTOR_VERSION = "mink-privacy-scan-3.0.0"
SAMPLE_MODULUS = 20
ALWAYS_HEAD = 100

KEYWORD_RULES = {
    "PRIVATE_KEY": ("-----begin",),
    "AWS_KEY": ("akia", "asia"),
    "GITHUB_TOKEN": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    "SLACK_TOKEN": ("xoxb-", "xoxp-", "xoxa-", "xoxr-", "xoxs-"),
    "GOOGLE_API_KEY": ("aiza",),
    "GOOGLE_OAUTH_SECRET": ("gocspx-",),
    "STRIPE_KEY": ("sk_live_", "rk_live_", "sk_test_", "rk_test_"),
    "JWT": ("eyj",),
    "BEARER": ("bearer ",),
    "PASSWORD_ASSIGN": ("password", "passwd", "pwd", "secret", "api_key",
                        "api-key", "apikey", "access_token", "access-token"),
}
DB_KINDS = ("postgres", "postgresql", "mysql", "mongodb", "redis://", "amqp")
BENCH_KEYWORDS = ("swe-bench", "swebench", "multi-swe-bench", "terminal-bench",
                  "humaneval", "human_eval", "evalplus", "mbpp", "mmlu", "gsm8k",
                  "test_patch", "gold_patch", "fail_to_pass", "pass_to_pass",
                  "instance_id")
STRONG_A = ("fail_to_pass", "pass_to_pass")
STRONG_B = ("instance_id", "test_patch")
STRONG_C = ("instance_id", "gold_patch")
STRONG_D = ("instance_id", "patch")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"completed": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "detector_version": DETECTOR_VERSION, "sample_modulus": SAMPLE_MODULUS,
            "always_head": ALWAYS_HEAD}


def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def main():
    state = load_state()
    files = sorted(f for f in os.listdir(CLEAN) if f.endswith(".clean.jsonl.gz"))
    for fname in files:
        rid = fname.split(".clean.jsonl.gz")[0]
        if rid in state["completed"]:
            print(f"SKIP {rid}", flush=True)
            continue
        t0 = time.time()
        pii_path = os.path.join(PARTS, rid + ".csv")
        bench_path = os.path.join(BENCH_PARTS, rid + ".csv")
        tmp_pii, tmp_bench = pii_path + ".tmp", bench_path + ".tmp"
        keyword_counts = Counter()
        sampled_rule = Counter()
        sampled_class = Counter()
        action_counts = Counter()
        bench_counts = Counter()
        records = sampled = flagged = strong = 0
        with gzip.open(os.path.join(CLEAN, fname), "rt", encoding="utf-8", errors="replace") as fin, \
                open(tmp_pii, "w", encoding="utf-8", newline="") as fp, \
                open(tmp_bench, "w", encoding="utf-8", newline="") as fb:
            wp, wb = csv.writer(fp), csv.writer(fb)
            wp.writerow(["record_id", "original_sha256", "rule_ids", "privacy_class",
                         "action", "detector_version", "coverage", "redacted_output_sha256"])
            wb.writerow(["record_id", "original_sha256", "indicators", "match_strength",
                         "action", "detector_version"])
            for idx, line in enumerate(fin):
                records += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get("text") or ""
                sha = obj.get("sha256") or ""
                low = text.lower()

                # Full-corpus keyword census (cheap, complete for these substrings).
                for rule, kws in KEYWORD_RULES.items():
                    if any(k in low for k in kws):
                        keyword_counts[rule] += 1
                if "://" in low and any(k in low for k in DB_KINDS):
                    keyword_counts["DB_URL"] += 1

                # Benchmark markers: complete substring census.
                present = [k for k in BENCH_KEYWORDS if k in low]
                if present:
                    bench_counts["BENCHMARK_MENTION"] += 1
                for k in present:
                    bench_counts["kw:" + k] += 1
                is_strong = (all(k in low for k in STRONG_A) or
                             all(k in low for k in STRONG_B) or
                             all(k in low for k in STRONG_C) or
                             all(k in low for k in STRONG_D))
                if is_strong:
                    strong += 1
                    bench_counts["STRONG_EVAL_RECORD"] += 1
                    wb.writerow([rid, sha, ";".join(sorted(present)), "STRONG_EVAL_RECORD",
                                 "HOLD_FOR_EVAL_REVIEW", DETECTOR_VERSION])

                # Deterministic contextual sample.
                is_sample = (idx < ALWAYS_HEAD) or (
                    len(sha) >= 8 and int(sha[:8], 16) % SAMPLE_MODULUS == 0)
                if not is_sample:
                    continue
                sampled += 1
                classes, _inds, _st = base.scan_record(text)
                for rule, cls in classes.items():
                    sampled_rule[rule] += 1
                    sampled_class[cls] += 1
                overall, action, rules = base.record_action(classes)
                if action and action != "RETAIN":
                    action_counts[action] += 1
                    flagged += 1
                    wp.writerow([rid, sha, rules, overall, action, DETECTOR_VERSION,
                                 "SAMPLED_5PCT_CONTEXT", ""])
        os.replace(tmp_pii, pii_path)
        os.replace(tmp_bench, bench_path)
        state["completed"][rid] = {
            "records": records,
            "sampled_records": sampled,
            "flagged_sampled_records": flagged,
            "strong_eval_records": strong,
            "keyword_rule_record_counts": dict(keyword_counts),
            "sampled_rule_record_counts": dict(sampled_rule),
            "sampled_class_record_counts": dict(sampled_class),
            "action_counts": dict(action_counts),
            "benchmark_counts": dict(bench_counts),
            "seconds": round(time.time() - t0, 1),
        }
        save_state(state)
        print(f"DONE {rid} records={records} sampled={sampled} flagged={flagged} "
              f"strong={strong} sec={time.time()-t0:.1f}", flush=True)
    print("SCAN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

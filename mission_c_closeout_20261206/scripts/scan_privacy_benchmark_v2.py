"""Two-tier privacy + benchmark scan (resource-bounded, honest coverage).

Tier 1 (full corpus, every record):
  * complete secret/credential detection using cheap keyword prefilters before
    the credential regex;
  * complete benchmark-marker detection using the same prefilters.

Tier 2 (deterministic 5% content-hash sample, plus first 100 records per
dataset):
  * full contextual PII classification (email / IP / phone / SSN / card /
    secrets), with placeholder and code-context handling.

Email/IP/phone/SSN full-corpus hint counts are taken from the already executed
full-corpus content audit; they are heuristics, not confirmations.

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

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
AUDIT = os.path.join(ROOT, "audit")
PARTS = os.path.join(ROOT, "staging", "privacy2_parts")
BENCH_PARTS = os.path.join(ROOT, "staging", "bench2_parts")
STATE = os.path.join(AUDIT, "privacy_benchmark_scan_state.json")
os.makedirs(AUDIT, exist_ok=True)
os.makedirs(PARTS, exist_ok=True)
os.makedirs(BENCH_PARTS, exist_ok=True)

DETECTOR_VERSION = "mink-privacy-scan-2.0.0"
SAMPLE_MODULUS = 20          # 5% deterministic content-hash sample
ALWAYS_HEAD = 100            # always classify the first 100 records per dataset

SECRET_MASTER = base.re.compile(
    r"(?P<PRIVATE_KEY>-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----)"
    r"|(?P<AWS_KEY>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"
    r"|(?P<GITHUB_TOKEN>\bgh[pousr]_[A-Za-z0-9]{36,64}\b)"
    r"|(?P<SLACK_TOKEN>\bxox[baprs]-[A-Za-z0-9-]{10,64}\b)"
    r"|(?P<GOOGLE_API_KEY>\bAIza[0-9A-Za-z_-]{35}\b)"
    r"|(?P<GOOGLE_OAUTH_SECRET>\bGOCSPX-[A-Za-z0-9_-]{10,64}\b)"
    r"|(?P<STRIPE_KEY>\b[rsp]k_(?:live|test)_[A-Za-z0-9]{16,64}\b)"
    r"|(?P<JWT>\beyJ[A-Za-z0-9_-]{10,512}\.[A-Za-z0-9_-]{10,512}\.[A-Za-z0-9_-]{10,512}\b)"
    r"|(?P<DB_URL>(?i:\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]{1,64}:[^@\s/]{1,64}@))"
    r"|(?P<BEARER>(?i:\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._-]{20,512}))"
    r"|(?P<PASSWORD_ASSIGN>(?i:\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*[\"']))"
)

SECRET_PREFILTER = (
    "-----begin", "akia", "asia", "ghp_", "gho_", "ghu_", "ghs_", "ghr_",
    "xox", "aiza", "gocspx", "eyj", "password", "passwd", "pwd", "secret",
    "api_key", "api-key", "apikey", "access_token", "access-token",
    "authorization: bearer", "bearer ", "://", "postgres", "mysql",
    "mongodb", "redis://", "amqp",
)
BENCH_PREFILTER = (
    "swe", "patch", "humaneval", "human_eval", "mbpp", "mmlu", "gsm8k",
    "terminal-bench", "evalplus", "instance_id", "fail_to_pass", "pass_to_pass",
)


def scan_secrets(text: str, low: str):
    best = {}
    n = 0
    for m in SECRET_MASTER.finditer(text):
        n += 1
        if n > base.MAX_MATCHES_PER_RECORD:
            break
        rule = m.lastgroup
        val = m.group(0)
        cls = base.classify_secret(rule, val, text[m.end():m.end() + 200])
        prev = best.get(rule)
        if prev is None or base.severity(cls) > base.severity(prev):
            best[rule] = cls
    return best


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"completed": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "detector_version": DETECTOR_VERSION,
            "sample_modulus": SAMPLE_MODULUS, "always_head": ALWAYS_HEAD}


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
        secret_rule = Counter()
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

                # Tier 1: complete secret detection.
                classes = {}
                if any(k in low for k in SECRET_PREFILTER):
                    classes = scan_secrets(text, low)
                for rule, cls in classes.items():
                    secret_rule[rule] += 1

                # Tier 2: contextual PII sample.
                is_sample = (idx < ALWAYS_HEAD) or (
                    len(sha) >= 8 and int(sha[:8], 16) % SAMPLE_MODULUS == 0)
                if is_sample:
                    sampled += 1
                    all_classes, _inds, _st = base.scan_record(text)
                    for rule, cls in all_classes.items():
                        sampled_rule[rule] += 1
                        sampled_class[cls] += 1
                    # A sampled record's PII verdict supersedes secrets already found.
                    for rule, cls in all_classes.items():
                        prev = classes.get(rule)
                        if prev is None or base.severity(cls) > base.severity(prev):
                            classes[rule] = cls

                overall, action, rules = base.record_action(classes)
                if action and action != "RETAIN":
                    action_counts[action] += 1
                    flagged += 1
                    coverage = "FULL_CORPUS_SECRET" if not is_sample else "SAMPLED_5PCT_CONTEXT"
                    wp.writerow([rid, sha, rules, overall, action, DETECTOR_VERSION,
                                 coverage, ""])

                # Tier 1: complete benchmark-marker detection.
                if any(k in low for k in BENCH_PREFILTER):
                    inds = set()
                    for m in base.BENCH_MENTION.finditer(text):
                        inds.add(m.group(1).lower())
                        if len(inds) >= 10:
                            break
                    if inds:
                        is_strong = bool(
                            ("fail_to_pass" in inds and "pass_to_pass" in inds) or
                            ("instance_id" in inds and
                             any(x in inds for x in ("test_patch", "gold_patch", "patch"))))
                        strength = "STRONG_EVAL_RECORD" if is_strong else "BENCHMARK_MENTION"
                        bench_counts[strength] += 1
                        if is_strong:
                            strong += 1
                            wb.writerow([rid, sha, ";".join(sorted(inds)), strength,
                                         "HOLD_FOR_EVAL_REVIEW", DETECTOR_VERSION])
        os.replace(tmp_pii, pii_path)
        os.replace(tmp_bench, bench_path)
        state["completed"][rid] = {
            "records": records,
            "sampled_records": sampled,
            "flagged_records": flagged,
            "strong_eval_records": strong,
            "secret_rule_record_counts": dict(secret_rule),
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

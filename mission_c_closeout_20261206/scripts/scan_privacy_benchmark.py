"""Layered privacy + benchmark-indicator scan over the 42 staged clean outputs.

Read-only over the protected promoted clean outputs. Writes only under the
isolated closeout workspace. Never records a sensitive value: only rule IDs,
record IDs, content hashes, and aggregate counts.

Classification is context-aware and heuristic. It is not a legal privacy
determination and cannot replace the human privacy-policy approval.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
AUDIT = os.path.join(ROOT, "audit")
PARTS = os.path.join(ROOT, "staging", "pii_parts")
BENCH_PARTS = os.path.join(ROOT, "staging", "bench_parts")
STATE = os.path.join(AUDIT, "pii_scan_state.json")
os.makedirs(AUDIT, exist_ok=True)
os.makedirs(PARTS, exist_ok=True)
os.makedirs(BENCH_PARTS, exist_ok=True)

DETECTOR_VERSION = "mink-privacy-scan-1.0.0"
MAX_MATCHES_PER_RECORD = 200

# Reserved / documentation / placeholder indicators.
RESERVED_EMAIL_DOMAINS = {
    "example.com", "example.org", "example.net", "test.com", "test.org",
    "localhost", "invalid", "example", "email.com", "domain.com",
}
ORG_EMAIL_DOMAINS = {
    "github.com", "gitlab.com", "apache.org", "python.org", "microsoft.com",
    "google.com", "golang.org", "rust-lang.org", "mozilla.org", "w3.org",
    "ietf.org", "rfc-editor.org", "kernel.org", "gnu.org", "opensource.org",
    "cloudflare.com", "amazon.com", "aws.amazon.com", "redhat.com",
    "ubuntu.com", "debian.org", "npmjs.com", "pypi.org", "docker.com",
}
SYNTHETIC_LOCALPARTS = {
    "test", "tests", "example", "examples", "foo", "bar", "baz", "user",
    "username", "yourname", "your.email", "you", "someone", "someoneelse",
    "noreply", "no-reply", "admin", "root", "mail", "email", "name",
    "john.doe", "jane.doe", "jdoe", "me", "demo", "sample",
}
SYNTHETIC_VALUES = {
    "password", "passwd", "secret", "changeme", "change_me", "yourpassword",
    "your_password", "your-api-key", "your_api_key", "api_key", "apikey",
    "xxxxxxxx", "xxxxxxxxxxxxxxxx", "dummy", "example", "placeholder",
    "redacted", "todo", "none", "null", "test", "testing", "12345678",
    "password123", "hunter2",
}

MASTER = re.compile(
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
    r"|(?P<EMAIL>\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,24}\b)"
    r"|(?P<IPV4>\b(?:\d{1,3}\.){3}\d{1,3}\b)"
    r"|(?P<IPV6>\b(?:[A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}\b)"
    r"|(?P<SSN>\b\d{3}-\d{2}-\d{4}\b)"
    r"|(?P<CARD>\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011|65\d{2})[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}(?:[ -]?\d{1,3})?\b)"
    r"|(?P<PHONE>(?<!\d)(?:\+\d{1,3}[ -])?(?:\(\d{3}\)[ -]?|\d{3}[-. ])\d{3}[-. ]\d{4}(?!\d))"
)

BENCH_MENTION = re.compile(
    r"(?i)\b(swe-?bench(?:_verified|_pro)?|multi-swe-bench|terminal-bench|"
    r"humaneval|human_eval|evalplus|mbpp|mmlu|gsm8k|test_patch|gold_patch|patch|"
    r"fail_to_pass|pass_to_pass|instance_id)\b"
)
BENCH_STRONG_A = re.compile(r"(?i)fail_to_pass")
BENCH_STRONG_B = re.compile(r"(?i)pass_to_pass")
BENCH_STRONG_C = re.compile(r"(?i)instance_id")
BENCH_STRONG_D = re.compile(r"(?i)(test_patch|gold_patch|\bpatch\b)")

SECRET_RULES = {"PRIVATE_KEY", "AWS_KEY", "GITHUB_TOKEN", "SLACK_TOKEN",
                "GOOGLE_API_KEY", "GOOGLE_OAUTH_SECRET", "STRIPE_KEY", "JWT",
                "DB_URL", "BEARER", "PASSWORD_ASSIGN"}
PERSONAL_RULES = {"EMAIL", "IPV6", "SSN", "CARD", "PHONE"}
NETWORK_RULES = {"IPV4"}

SEVERITY = {
    "CONFIRMED_SECRET": 5,
    "CONFIRMED_PAYMENT_DATA": 4,
    "PROBABLE_PERSONAL": 3,
    "AMBIGUOUS": 2,
    "PUBLIC_ORGANIZATIONAL_CONTACT": 1,
    "SYNTHETIC_OR_EXAMPLE": 0,
    "FALSE_POSITIVE": 0,
}


def luhn_ok(digits: str) -> bool:
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def classify_email(value: str, text_lower: str) -> str:
    v = value.lower()
    local, _, domain = v.partition("@")
    if domain in RESERVED_EMAIL_DOMAINS or domain.endswith(".example") or domain.endswith(".invalid"):
        return "SYNTHETIC_OR_EXAMPLE"
    if local in SYNTHETIC_LOCALPARTS or any(x in local for x in
                                             ("example", "test", "dummy", "foo", "bar")):
        return "SYNTHETIC_OR_EXAMPLE"
    if domain in ORG_EMAIL_DOMAINS or domain.endswith((".gov", ".edu")):
        return "PUBLIC_ORGANIZATIONAL_CONTACT"
    if "copyright" in text_lower or "authors" in text_lower or "maintainer" in text_lower:
        return "PUBLIC_ORGANIZATIONAL_CONTACT"
    return "PROBABLE_PERSONAL"


def classify_ipv4(value: str) -> str:
    parts = value.split(".")
    if len(parts) != 4 or any(not p.isdigit() or int(p) > 255 for p in parts):
        return "FALSE_POSITIVE"
    parts = [str(int(p)) for p in parts]
    if parts[0] == "127":
        return "SYNTHETIC_OR_EXAMPLE"
    if parts[0] == "0":
        return "FALSE_POSITIVE"
    if parts[0] == "10":
        return "FALSE_POSITIVE"
    if parts[0] == "192" and parts[1] == "168":
        return "FALSE_POSITIVE"
    if parts[0] == "172" and 16 <= int(parts[1]) <= 31:
        return "FALSE_POSITIVE"
    if value in ("192.0.2.1", "192.0.2.0") or value.startswith("192.0.2."):
        return "SYNTHETIC_OR_EXAMPLE"
    if value.startswith("198.51.100.") or value.startswith("203.0.113."):
        return "SYNTHETIC_OR_EXAMPLE"
    if value.endswith(".0") or value.endswith(".255") or value == "255.255.255.255":
        return "FALSE_POSITIVE"
    return "AMBIGUOUS"


def classify_phone(value: str, code_context: bool) -> str:
    digits = re.sub(r"\D", "", value)
    if digits in ("0000000000", "1111111111", "1234567890", "0123456789"):
        return "SYNTHETIC_OR_EXAMPLE"
    if "55501" in digits or digits.endswith("5550100") or "555-01" in value \
            or re.search(r"555[^\d]?01\d\d", value):
        return "SYNTHETIC_OR_EXAMPLE"
    if len(digits) < 10:
        return "FALSE_POSITIVE"
    has_separator = any(c in value for c in " ()-.")
    if not has_separator and not value.strip().startswith("+"):
        return "FALSE_POSITIVE" if code_context else "AMBIGUOUS"
    if code_context and not value.strip().startswith("+"):
        return "AMBIGUOUS"
    return "PROBABLE_PERSONAL"


def classify_ssn(value: str) -> str:
    if value in ("123-45-6789", "000-00-0000", "111-11-1111", "078-05-1120"):
        return "SYNTHETIC_OR_EXAMPLE"
    area, group, serial = value.split("-")
    if area in ("000", "666") or area.startswith("9") or group == "00" or serial == "0000":
        return "FALSE_POSITIVE"
    return "PROBABLE_PERSONAL"


def classify_card(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if not luhn_ok(digits):
        return "FALSE_POSITIVE"
    test_prefixes = ("4111111111111111", "4242424242424242", "5555555555554444",
                     "378282246310005", "6011111111111117", "30569309025904")
    if digits in test_prefixes or digits.startswith(("4111", "4242", "5555")):
        return "SYNTHETIC_OR_EXAMPLE"
    return "CONFIRMED_PAYMENT_DATA"


def classify_secret(rule: str, value: str, after: str = "") -> str:
    low = (value + " " + after[:160]).lower()
    if any(x in low for x in ("example", "xxxx", "your_", "your-", "dummy",
                              "placeholder", "redacted", "todo")):
        return "SYNTHETIC_OR_EXAMPLE"
    if rule == "PASSWORD_ASSIGN":
        m = re.match(r"([^\"']{8,64})[\"']", after[:160])
        if m and m.group(1).strip().lower() in SYNTHETIC_VALUES:
            return "SYNTHETIC_OR_EXAMPLE"
        return "CONFIRMED_SECRET"
    return "CONFIRMED_SECRET"


def severity(cls: str) -> int:
    return SEVERITY.get(cls, 2)


def scan_record(text: str):
    """Return (per-rule best class, benchmark indicators, strong flag)."""
    lower = None
    code_context = None
    best = {}
    n = 0
    for m in MASTER.finditer(text):
        n += 1
        if n > MAX_MATCHES_PER_RECORD:
            break
        rule = m.lastgroup
        val = m.group(0)
        if rule in SECRET_RULES:
            cls = classify_secret(rule, val, text[m.end():m.end() + 200])
        elif rule == "EMAIL":
            if lower is None:
                lower = text.lower()
            cls = classify_email(val, lower)
        elif rule == "IPV4":
            cls = classify_ipv4(val)
        elif rule == "IPV6":
            cls = "SYNTHETIC_OR_EXAMPLE" if val.startswith(("::1", "fe80", "2001:db8")) else "AMBIGUOUS"
        elif rule == "SSN":
            cls = classify_ssn(val)
        elif rule == "CARD":
            cls = classify_card(val)
        elif rule == "PHONE":
            if code_context is None:
                code_context = bool(re.search(
                    r"(?m)^(?:def |class |import |from \w+ import|#include|package |"
                    r"function |const |let |var |public |private |static |<?php|"
                    r"#!/bin/|using namespace|fn |impl |func )", text))
            cls = classify_phone(val, code_context)
        else:
            cls = "AMBIGUOUS"
        prev = best.get(rule)
        if prev is None or severity(cls) > severity(prev):
            best[rule] = cls
    inds = set()
    for m in BENCH_MENTION.finditer(text):
        inds.add(m.group(1).lower())
        if len(inds) >= 10:
            break
    strong = bool(("fail_to_pass" in inds and "pass_to_pass" in inds) or
                  ("instance_id" in inds and
                   any(x in inds for x in ("test_patch", "gold_patch", "patch"))))
    return best, inds, strong


def record_action(classes) -> tuple[str, str, str]:
    """Return (overall class, action, rules)."""
    if not classes:
        return "", "", ""
    overall = max(classes.values(), key=severity)
    rules = ";".join(sorted(classes))
    if overall in ("CONFIRMED_SECRET", "CONFIRMED_PAYMENT_DATA",
                   "PROBABLE_PERSONAL", "AMBIGUOUS", "PROBABLE_PERSONAL"):
        return overall, "QUARANTINE_RECORD", rules
    if overall == "PUBLIC_ORGANIZATIONAL_CONTACT":
        return overall, "RETAIN_PENDING_JUSTIFICATION", rules
    return overall, "RETAIN", rules


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"completed": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def main():
    only = set(sys.argv[1:])
    state = load_state()
    files = sorted(f for f in os.listdir(CLEAN) if f.endswith(".clean.jsonl.gz"))
    if only:
        files = [f for f in files if f.split(".clean.jsonl.gz")[0] in only]
    for fname in files:
        rid = fname.split(".clean.jsonl.gz")[0]
        if rid in state["completed"]:
            print(f"SKIP {rid}", flush=True)
            continue
        t0 = time.time()
        pii_path = os.path.join(PARTS, rid + ".csv")
        bench_path = os.path.join(BENCH_PARTS, rid + ".csv")
        rule_counts = Counter()
        class_counts = Counter()
        action_counts = Counter()
        bench_counts = Counter()
        records = 0
        flagged = 0
        strong = 0
        tmp_pii = pii_path + ".tmp"
        tmp_bench = bench_path + ".tmp"
        with gzip.open(os.path.join(CLEAN, fname), "rt", encoding="utf-8", errors="replace") as fin, \
                open(tmp_pii, "w", encoding="utf-8", newline="") as fp, \
                open(tmp_bench, "w", encoding="utf-8", newline="") as fb:
            wp = csv.writer(fp)
            wb = csv.writer(fb)
            wp.writerow(["record_id", "original_sha256", "rule_ids", "privacy_class",
                         "action", "detector_version", "redacted_output_sha256"])
            wb.writerow(["record_id", "original_sha256", "indicators",
                         "match_strength", "action", "detector_version"])
            for line in fin:
                records += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get("text") or ""
                sha = obj.get("sha256") or ""
                classes, inds, is_strong = scan_record(text)
                for rule, cls in classes.items():
                    rule_counts[rule] += 1
                    class_counts[cls] += 1
                overall, action, rules = record_action(classes)
                if action and action != "RETAIN":
                    action_counts[action] += 1
                    flagged += 1
                    wp.writerow([rid, sha, rules, overall, action, DETECTOR_VERSION, ""])
                if inds:
                    strength = "STRONG_EVAL_RECORD" if is_strong else "BENCHMARK_MENTION"
                    bench_counts[strength] += 1
                    if is_strong:
                        strong += 1
                    wb.writerow([rid, sha, ";".join(sorted(inds)), strength,
                                 "HOLD_FOR_EVAL_REVIEW" if is_strong else "REVIEW",
                                 DETECTOR_VERSION])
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
            "seconds": round(time.time() - t0, 1),
        }
        save_state(state)
        print(f"DONE {rid} records={records} flagged={flagged} strong={strong} "
              f"sec={time.time()-t0:.1f}", flush=True)
    print("SCAN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

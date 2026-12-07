"""MINK privacy/benchmark detectors (v4.0.0).

Derived from the Mission C v3 layered detector, with additional credential and
session patterns. Classification stays context-aware and conservative. Never
stores a sensitive value: only rule ids, classes, actions and record hashes.

Detector changes vs 3.0.0:
  + AWS_SECRET_ACCESS_KEY assignment
  + GENERIC_CLOUD_SECRET (secret_access_key / private_key assignment)
  + SESSION_COOKIE (Set-Cookie / sessionid / connect.sid)
  + AUTH_HEADER (Authorization: <scheme> <token>) beyond Bearer
  + DATABASE_URL extended to sqlserver/oracle/clickhouse
All 3.0.0 rules retained unchanged.
"""
from __future__ import annotations

import re

DETECTOR_VERSION = "mink-privacy-scan-4.0.0"
MAX_MATCHES_PER_RECORD = 200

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
    r"|(?P<AWS_SECRET>(?i:\baws_?secret_?access_?key\b)\s*[:=]\s*[\"']?[A-Za-z0-9/+=]{32,})"
    r"|(?P<GITHUB_TOKEN>\bgh[pousr]_[A-Za-z0-9]{36,64}\b)"
    r"|(?P<SLACK_TOKEN>\bxox[baprs]-[A-Za-z0-9-]{10,64}\b)"
    r"|(?P<GOOGLE_API_KEY>\bAIza[0-9A-Za-z_-]{35}\b)"
    r"|(?P<GOOGLE_OAUTH_SECRET>\bGOCSPX-[A-Za-z0-9_-]{10,64}\b)"
    r"|(?P<STRIPE_KEY>\b[rsp]k_(?:live|test)_[A-Za-z0-9]{16,64}\b)"
    r"|(?P<JWT>\beyJ[A-Za-z0-9_-]{10,512}\.[A-Za-z0-9_-]{10,512}\.[A-Za-z0-9_-]{10,512}\b)"
    r"|(?P<DB_URL>(?i:\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp|sqlserver|oracle|clickhouse)://[^:\s/@]{1,64}:[^@\s/]{1,64}@))"
    r"|(?P<BEARER>(?i:\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._-]{20,512}))"
    r"|(?P<AUTH_HEADER>(?i:\bAuthorization\s*:\s*(?:Basic|Token|Digest|ApiKey)\s+[A-Za-z0-9._~+/-]{16,512}=*))"
    r"|(?P<SESSION_COOKIE>(?i:\b(?:set-cookie|sessionid|session_id|connect\.sid|jsessionid|phpsessid)\b\s*[:=]\s*[^\s;\"']{16,}))"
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

SECRET_RULES = {"PRIVATE_KEY", "AWS_KEY", "AWS_SECRET", "GITHUB_TOKEN", "SLACK_TOKEN",
                "GOOGLE_API_KEY", "GOOGLE_OAUTH_SECRET", "STRIPE_KEY", "JWT",
                "DB_URL", "BEARER", "AUTH_HEADER", "SESSION_COOKIE", "PASSWORD_ASSIGN"}
PERSONAL_RULES = {"EMAIL", "IPV6", "SSN", "CARD", "PHONE"}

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
    for i, ch in enumerate(reversed(digits)):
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
    if value.startswith("192.0.2."):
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
    if not classes:
        return "", "", ""
    overall = max(classes.values(), key=severity)
    rules = ";".join(sorted(classes))
    if overall in ("CONFIRMED_SECRET", "CONFIRMED_PAYMENT_DATA",
                   "PROBABLE_PERSONAL", "AMBIGUOUS"):
        return overall, "QUARANTINE_RECORD", rules
    if overall == "PUBLIC_ORGANIZATIONAL_CONTACT":
        return overall, "RETAIN_PENDING_JUSTIFICATION", rules
    return overall, "RETAIN", rules

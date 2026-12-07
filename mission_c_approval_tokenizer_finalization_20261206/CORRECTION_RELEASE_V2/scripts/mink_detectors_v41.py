"""MINK privacy/benchmark detectors v4.1.0 (corrected integrity release).

v4.1 retains every v4.0 rule and classification function unchanged, but removes
the silent 200-match truncation from the classification path:

  * classification continues to a hard safety cap of 10,000 matches;
  * every record reports match_count, match_limit_200_reached and
    classification_complete;
  * no sensitive value is stored.

v4.0 remains the detector that produced the historical full-corpus scan. v4.1 is
the detector for any future full-corpus rerun and for the integrity tests.
"""
from __future__ import annotations

import re

from mink_detectors_v40 import (  # noqa: F401  (re-exported for tests/callers)
    BENCH_MENTION,
    MASTER,
    SECRET_RULES,
    SEVERITY,
    classify_card,
    classify_email,
    classify_ipv4,
    classify_phone,
    classify_secret,
    classify_ssn,
    severity,
)

DETECTOR_VERSION = "mink-privacy-scan-4.1.0"
MAX_MATCHES_PER_RECORD = 200          # historical measurement threshold
MAX_MATCHES_HARD_CAP = 10_000         # safety bound; classification complete below it


def scan_record_ex(text: str):
    """Scan one record; return classes, indicators, strong flag, match metadata."""
    lower = None
    code_context = None
    best = {}
    match_count = 0
    hard_cap_reached = False
    for m in MASTER.finditer(text):
        match_count += 1
        if match_count > MAX_MATCHES_HARD_CAP:
            match_count = MAX_MATCHES_HARD_CAP
            hard_cap_reached = True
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
    meta = {
        "match_count": match_count,
        "match_count_at_least": match_count,
        "match_limit_200_reached": match_count >= MAX_MATCHES_PER_RECORD,
        "hard_cap_reached": hard_cap_reached,
        "classification_complete": not hard_cap_reached,
    }
    return best, inds, strong, meta


def scan_record(text: str):
    """Backward-compatible v4.0 API; limit metadata is discarded."""
    best, inds, strong, _ = scan_record_ex(text)
    return best, inds, strong


def record_action(classes):
    """Same fail-closed policy as v4.0."""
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

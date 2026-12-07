"""Run the 23 privacy regression fixtures against the v4 detector."""
from __future__ import annotations

import json
import os
import sys

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
sys.path.insert(0, os.path.join(W, "scripts"))
import mink_detectors as det  # noqa: E402

FIXTURES = [
    ("reserved_example_email", "Contact user@example.com for details.", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("personal_email", "Contact jane.doe.personal@gmail.com for details.", "PROBABLE_PERSONAL", "QUARANTINE_RECORD"),
    ("public_org_email", "Maintained by support@github.com.", "PUBLIC_ORGANIZATIONAL_CONTACT", "RETAIN_PENDING_JUSTIFICATION"),
    ("private_ipv4", "server ip = 192.168.1.10", "FALSE_POSITIVE", "RETAIN"),
    ("reserved_ipv4", "documentation uses 203.0.113.7 as example", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("public_ipv4", "resolver 8.8.4.4 answered", "AMBIGUOUS", "QUARANTINE_RECORD"),
    ("reserved_phone", "call (555) 555-0100 now", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("probable_phone", "call +1 415 867 5309 now", "PROBABLE_PERSONAL", "QUARANTINE_RECORD"),
    ("test_ssn", "ssn 123-45-6789", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("probable_ssn", "ssn 234-56-7890", "PROBABLE_PERSONAL", "QUARANTINE_RECORD"),
    ("test_card", "card 4111 1111 1111 1111", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("luhn_card", "card 4000 0000 0000 0002", "CONFIRMED_PAYMENT_DATA", "QUARANTINE_RECORD"),
    ("example_aws", "aws AKIAIOSFODNN7EXAMPLE", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("real_looking_aws", "aws AKIAABCDEFGHIJKLMNOP", "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
    ("private_key", "-----BEGIN RSA PRIVATE KEY-----", "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
    ("synthetic_password", 'password = "changeme"', "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("secret_password", 'password = "S3cr3t-P@ss"', "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
    ("db_credentials", "postgres://admin:hunter2@db.internal/app", "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
    ("code_context_phone", "def f():\n    t = 415-867-5309\n    return t", "AMBIGUOUS", "QUARANTINE_RECORD"),
    ("no_pii", "The quick brown fox jumps over the lazy dog.", "", ""),
    ("reserved_org_email", "email test@example.org", "SYNTHETIC_OR_EXAMPLE", "RETAIN"),
    ("bearer_token", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456", "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
    ("jwt_token", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", "CONFIRMED_SECRET", "QUARANTINE_RECORD"),
]

results = []
for name, text, exp_cls, exp_act in FIXTURES:
    classes, inds, strong = det.scan_record(text)
    overall, action, rules = det.record_action(classes)
    ok = (overall == exp_cls and action == exp_act)
    results.append({"fixture": name, "expected_class": exp_cls, "actual_class": overall,
                    "expected_action": exp_act, "actual_action": action, "rules": rules,
                    "pass": ok})

payload = {"detector_version": det.DETECTOR_VERSION, "fixtures": len(results),
           "passed": sum(1 for r in results if r["pass"]),
           "failed": [r for r in results if not r["pass"]], "results": results}
os.makedirs(os.path.join(W, "privacy"), exist_ok=True)
path = os.path.join(W, "privacy", "privacy_regression_results_v4.json")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps({"fixtures": payload["fixtures"], "passed": payload["passed"],
                  "failed": payload["failed"]}, indent=2))

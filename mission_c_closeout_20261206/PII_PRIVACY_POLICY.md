# MINK PII / Privacy Policy

**Date:** 2026-12-06
**Detector version:** `mink-privacy-scan-3.0.0`
**Machine-readable results:** `PII_SCAN_SUMMARY.json`, `PII_REDACTION_MANIFEST.csv`
**Regression fixtures:** 23 synthetic cases, **23 / 23 pass** (`audit/pii_regression_results.json`)
**Approval status:** `HUMAN_APPROVAL_REQUIRED` (register A-06)

This policy defines how sensitive data is *detected*, *classified*, *handled* and
*approved*. It does not itself clear any record. No sensitive value is ever printed,
logged, or written by the scanner.

---

## 1. Principles

1. **Detect before use.** No record enters an approved corpus until it has passed the
   privacy gate.
2. **Never print secrets.** The scanner records only `record_id`, `original_sha256`,
   rule ids, class, action and detector version. Values are never stored.
3. **Layered, context-aware.** A bare pattern is not a verdict. Each match is classified
   with surrounding context (example domains, reserved ranges, code context, placeholders).
4. **Quarantine, don't silently edit.** Suspicious records are held for review. The
   original clean output is never modified in place; any redaction happens on a staged
   copy with both original and redacted hashes recorded.
5. **Explicit human sign-off.** Borderline categories require the approved policy below.

## 2. Two-tier coverage (honest, resource-bounded)

| Tier | Scope | What runs |
|---|---|---|
| 1 | **Every record (100%)** | Secret/credential keyword census; benchmark-marker census |
| 2 | **Deterministic 5% sample** + first 100 records/dataset | Full layered regex classification: email, IPv4, IPv6, phone, SSN, card, credentials |

The 5% sample is selected by `int(sha256[:8], 16) % 20 == 0` — stable and reproducible.
Exact totals are in `PII_SCAN_SUMMARY.json` (`totals`, `coverage`).

Full-corpus heuristic *hint* counts from the earlier content audit (email-like, IPv4-like,
phone-like, SSN-like) are recorded in the same summary as hints, not confirmations.

## 3. Classification taxonomy

| Class | Meaning | Default action |
|---|---|---|
| `CONFIRMED_SECRET` | Live-looking credential / private key / token / DB URL with password | **QUARANTINE_RECORD** |
| `CONFIRMED_PAYMENT_DATA` | Luhn-valid card number that is not a known test number | **QUARANTINE_RECORD** |
| `PROBABLE_PERSONAL` | Personal email, personal phone, SSN-like value, personal IP | **QUARANTINE_RECORD** |
| `PUBLIC_ORGANIZATIONAL_CONTACT` | Role/org address (e.g. `support@…`, `security@…`), public resolver IP | `RETAIN_PENDING_JUSTIFICATION` |
| `SYNTHETIC_OR_EXAMPLE` | `example.com/.org/.net`, `203.0.113.0/24`, `198.51.100.0/24`, `192.0.2.0/24`, `555-01xx`, `123-45-6789`, `4111 1111 1111 1111`, `AKIA…EXAMPLE`, `changeme` | **RETAIN** |
| `FALSE_POSITIVE` | RFC1918/loopback IPs, non-Luhn digit strings, version numbers | **RETAIN** |
| `AMBIGUOUS` | Public IPs, numbers inside code, unclassifiable matches | **QUARANTINE_RECORD** |

Severity order used when a record matches several rules:
`CONFIRMED_* > PROBABLE_PERSONAL > AMBIGUOUS > PUBLIC_ORGANIZATIONAL_CONTACT > SYNTHETIC_OR_EXAMPLE > FALSE_POSITIVE`.

## 4. Detection rules

**Credentials:** private-key headers, AWS access keys (`AKIA`/`ASIA`), GitHub tokens
(`ghp_/gho_/ghu_/ghs_/ghr_`), Slack tokens (`xox[baprs]-`), Google API keys (`AIza…`),
Google OAuth secrets (`GOCSPX-`), Stripe keys (`sk_/rk_ live/test`), JWTs (`eyJ…`),
database URLs with embedded credentials, `Authorization: Bearer …`, and
`password/passwd/pwd/secret/api_key/access_token = "…"` assignments.

**Personal data:** emails, IPv4, IPv6, phone numbers, US SSN patterns, and payment-card
numbers with Luhn validation.

### 4.1 Context rules (why precision is non-trivial)

- Reserved documentation IP ranges and RFC1918/loopback addresses are not personal.
- `555-0100…555-0199` are reserved fictional phone numbers → synthetic.
- `123-45-6789` is the canonical test SSN → synthetic; other `ddd-dd-dddd` values are
  probable personal.
- Card numbers are Luhn-checked before classification, then test prefixes are
  recognised. A Luhn-valid non-test number is `CONFIRMED_PAYMENT_DATA`.
- Credential matches whose surrounding text contains `example`, `xxxx`, `your_`, `dummy`,
  `placeholder`, `redacted`, `todo`, or a known placeholder value → synthetic.
- Phone/SSN-like values inside code context are downgraded to `AMBIGUOUS` (quarantine),
  not auto-retained.

## 5. Regression fixtures (detector is tested, not assumed)

23 synthetic fixtures exercise true positives, false positives, and placeholders.
Result: **23 / 23 pass** (`audit/pii_regression_results.json`). Examples:

| Fixture | Expected | Actual |
|---|---|---|
| `user@example.com` | SYNTHETIC / RETAIN | same |
| `jane.doe.personal@gmail.com` | PROBABLE_PERSONAL / QUARANTINE | same |
| `support@github.com` | PUBLIC_ORG / RETAIN_PENDING | same |
| `192.168.1.10` | FALSE_POSITIVE / RETAIN | same |
| `8.8.4.4` | AMBIGUOUS / QUARANTINE | same |
| `(555) 555-0100` | SYNTHETIC / RETAIN | same |
| `+1 415 867 5309` | PROBABLE_PERSONAL / QUARANTINE | same |
| `123-45-6789` | SYNTHETIC / RETAIN | same |
| `234-56-7890` | PROBABLE_PERSONAL / QUARANTINE | same |
| `4111 1111 1111 1111` | SYNTHETIC / RETAIN | same |
| `4000 0000 0000 0002` | CONFIRMED_PAYMENT_DATA / QUARANTINE | same |
| `AKIAIOSFODNN7EXAMPLE` | SYNTHETIC / RETAIN | same |
| `AKIAABCDEFGHIJKLMNOP` | CONFIRMED_SECRET / QUARANTINE | same |
| `password = "changeme"` | SYNTHETIC / RETAIN | same |
| `password = "S3cr3t-P@ss"` | CONFIRMED_SECRET / QUARANTINE | same |
| `postgres://admin:hunter2@db.internal/app` | CONFIRMED_SECRET / QUARANTINE | same |
| `Authorization: Bearer …` | CONFIRMED_SECRET / QUARANTINE | same |
| JWT | CONFIRMED_SECRET / QUARANTINE | same |

## 6. Handling and storage

- The scanner is **read-only** over `D:\mink_mission_staging\clean`.
- Flagged records are listed by hash only in `PII_REDACTION_MANIFEST.csv`.
- Any future redaction must: copy to a staged file, replace only the matched span,
  recompute the record `sha256`, and record both original and redacted hashes plus the
  rule id and detector version.
- Quarantined records are excluded from any eligible corpus until a human clears them.

## 7. Limits of this policy

- Contextual classification is a **5% sample**, not every record. Full-corpus coverage is
  limited to the keyword/secret census and benchmark markers.
- Detection is heuristic; false negatives are possible, especially for unusual formats,
  non-English personal data, or secrets split across lines.
- No record is declared safe solely by this scanner.

## 8. Human decision required (A-06)

The following must be approved by the privacy/data-protection owner:

1. The taxonomy and default actions in §3.
2. The treatment of `PUBLIC_ORGANIZATIONAL_CONTACT` and `AMBIGUOUS` categories.
3. That a 5% contextual sample plus full secret census is an acceptable gate, or that a
   full 100% contextual scan must be run before training.
4. The quarantine disposition and the rule that quarantined records cannot enter the
   eligible corpus.

Until A-06 is approved, privacy status is **OPEN** and the corpus is not training-ready.

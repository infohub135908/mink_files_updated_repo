# MINK Privacy Policy (v4.0.0)

## Coverage
- **Full-corpus secret/credential census**: Every record (keyword + regex)
- **Full-corpus benchmark marker census**: Every record
- **Full-corpus contextual PII classification**: Every record (v4 scan)

## Detector Version
mink-privacy-scan-4.0.0 (extends v3 with: AWS_SECRET, GENERIC_CLOUD_SECRET, SESSION_COOKIE, AUTH_HEADER, extended DATABASE_URL)

## Classification Policy
1. **CONFIRMED_SECRET** → QUARANTINE_RECORD (redact if semantics preserved)
2. **CONFIRMED_PAYMENT_DATA** → QUARANTINE_RECORD
3. **PROBABLE_PERSONAL** → QUARANTINE_RECORD
4. **AMBIGUOUS** → QUARANTINE_RECORD
5. **PUBLIC_ORGANIZATIONAL_CONTACT** → RETAIN_PENDING_JUSTIFICATION
6. **SYNTHETIC_OR_EXAMPLE** → RETAIN
7. **FALSE_POSITIVE** → RETAIN

## Redaction vs Exclusion
- Redact when surrounding technical content remains valid
- Exclude/quarantine when redaction would leave misleading/unsafe content
- All actions recorded with record SHA-256, rule IDs, class, action, detector version

## Residual Limitations
- Heuristic detector; cannot guarantee zero false negatives
- Contextual classification uses regex + context rules, not ML
- Human review required for borderline categories
- No sensitive values stored in manifests

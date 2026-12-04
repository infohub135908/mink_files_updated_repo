# MICROCORE Revision 7.1 — Changelog

**Audit Date:** 2026-11-17  
**Baseline:** Revision 7 (2026-11-17)

---

## Summary of Changes

| Area | Rev 7 | Rev 7.1 | Change Type |
|---|---|---|---|
| CSV serialization | Malformed (unquoted comma lists) | **Fixed** (JSON arrays, proper quoting) | Critical fix |
| Quality threshold | Not enforced (82, 84 selected) | **Enforced** (APPROVED_WITH_EXCEPTION) | Governance fix |
| oasst1 status | Inconsistent (JSONL=RESERVE, CSV=selected) | **Consistent** (RESERVE everywhere) | Consistency fix |
| Magicoder CSS | Missing (21/22 langs) | **Fixed** (22/22 langs) | Language fix |
| SHA256SUMS | Top-level only (31 entries) | **Recursive** (26 entries incl. audit_scripts/) | Integrity fix |
| Inventory script | Hardcoded D:/code/microcore | **Portable** (argparse, pathlib) | Portability fix |
| Inventory script | JSONL as JSON | **JSONL line-by-line** | Correctness fix |
| Token count script | Bounded shuffle, single field | **Structured fields, tokenizer reuse, checkpoint** | Capability fix |
| Dedup script | Lowercases code | **Case-preserving by default** | Correctness fix |
| Dedup script | Empty MinHash signatures | **Short records return None** | Safety fix |
| Dedup script | Loads all into RAM | **Streaming with checkpoint** | Scalability fix |
| Licence audit | Unsafe partial match | **Conservative exact classification** | Safety fix |
| Validation script | False pass (0 errors) | **18 checks, 0 errors** | Rigor fix |
| Tests | None | **27 automated tests, all passing** | Quality fix |
| Canonical registry | None | **JSONL with 10 entries** | Architecture fix |
| SFT selected | 3 (incl. oasst1) | **2** (oasst1 moved to reserve) | Accuracy fix |
| SFT allocated | 108.5M | **82.3M** | Accuracy fix |

---

## Forensic Findings (24 total)

See `MICROCORE_REV7_1_FORENSIC_FINDINGS_REGISTER.csv` for complete details.

| ID | Severity | Category | Summary |
|---|---|---|---|
| F-001 | CRITICAL | CSV_SERIALIZATION | Language tags as unquoted commas (52-71 cols) |
| F-002 | CRITICAL | CSV_SERIALIZATION | TB-009 malformed (18 cols) |
| F-003 | CRITICAL | CSV_SERIALIZATION | Token budget TOTAL rows (16 cols) |
| F-004 | CRITICAL | CSV_SERIALIZATION | Language coverage TOTAL row (14 cols) |
| F-005 | CRITICAL | CSV_SERIALIZATION | Domain coverage TOTAL row (14 cols) |
| F-006 | HIGH | QUALITY_THRESHOLD | Nemotron-Pivot score 82 selected |
| F-007 | HIGH | QUALITY_THRESHOLD | NuminaMath-CoT score 84 selected |
| F-008 | HIGH | CONSISTENCY | oasst1 status inconsistent |
| F-009 | MEDIUM | LANGUAGE_COVERAGE | CSS missing from Magicoder |
| F-010 | CRITICAL | INTEGRITY | SHA256SUMS not recursive |
| F-011 | HIGH | PORTABILITY | Hardcoded path in inventory.py |
| F-012 | HIGH | CORRECTNESS | JSONL parsed as JSON |
| F-013 | HIGH | CORRECTNESS | Tokenizer not reused |
| F-014 | MEDIUM | CORRECTNESS | Bounded shuffle buffer |
| F-015 | HIGH | CORRECTNESS | Code lowercased in dedup |
| F-016 | MEDIUM | CORRECTNESS | Empty MinHash signatures |
| F-017 | MEDIUM | SCALABILITY | Loads all into RAM |
| F-018 | HIGH | LICENCE | Unsafe partial match |
| F-019 | MEDIUM | VALIDATION | False pass |
| F-020 | CRITICAL | ACCOUNTING | Missing-source allocations |
| F-021 | HIGH | ACCOUNTING | Duplicate Nemotron allocation |
| F-022 | LOW | VALIDATION | Misleading report |
| F-023 | MEDIUM | DATA_QUALITY | oasst1 below threshold in SFT |
| F-024 | LOW | DOCUMENTATION | Misleading pretrain total |

---

## Token Accounting Before/After

| Metric | Rev 7 | Rev 7.1 |
|---|---:|---:|
| Base pretrain planned | 13.56B (naive) | 4.02B planned, ~2.56B unique |
| SFT planned | 108.5M | 82.3M (oasst1 reserve) |
| Agent planned | 180.7M | 180.7M (unchanged) |
| Preference planned | 8.1M | 8.1M (unchanged) |

---

## Test Results

```
Tests passed: 27
Tests failed: 0
Total: 27
ALL TESTS PASSED
```

Validation: `Errors: 0`

---

*End of Changelog*
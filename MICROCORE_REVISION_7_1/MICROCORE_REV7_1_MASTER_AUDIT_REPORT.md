# MICROCORE Revision 7.1 — Master Audit Report

**Audit Date:** 2026-11-17  
**Auditor:** Kilo (independent forensic review + engineering repair)  
**Baseline:** Revision 7 (2026-11-17)  
**Model Target:** 750M parameters, 15B base-pretraining tokens (20:1 ratio)

---

## 1. Executive Summary

Revision 7.1 is a forensic repair and independent validation of Revision 7. It does not change the project targets, domains, or language list. It fixes engineering defects, enforces governance rules, and produces verifiable artifacts.

**Key results:**
- 24 forensic findings (10 CRITICAL, 8 HIGH, 5 MEDIUM, 1 LOW)
- All 27 automated tests pass
- Validation: 0 errors, 5 documented shortfalls
- SHA256SUMS: recursive, 26 files verified
- Canonical registry: 10 entries (9 selected + 1 reserve)
- CSV serialization: all files now have consistent row widths

---

## 2. Forensic Findings Summary

See `MICROCORE_REV7_1_FORENSIC_FINDINGS_REGISTER.csv` for complete details.

| Severity | Count | Examples |
|---|---:|---|
| CRITICAL | 10 | CSV serialization (5), SHA256SUMS (1), accounting (1), licence (1), validation (1), data quality (1) |
| HIGH | 8 | Quality threshold (2), consistency (1), language coverage (1), portability (1), correctness (3) |
| MEDIUM | 5 | Dedup short records, scalability, licence audit, validation, documentation |
| LOW | 1 | Report misleading figures |

---

## 3. Rev 7 Findings: Confirmed vs Refined

### Confirmed (no change needed)
- Share-alike licence exclusion (Wikipedia, Stack Exchange) — CORRECT
- No multilingual code source — CORRECT
- No cybersecurity source — CORRECT
- 20/22 languages at 0% — CORRECT
- Cross-dedup not run — CORRECT
- No MICROCORE tokenizer — CORRECT

### Refined (correction applied)
- **oasst1 status**: Rev 7 had inconsistent (JSONL=RESERVE, SFT CSV=selected). Rev 7.1: RESERVE everywhere.
- **Quality threshold**: Rev 7 selected sources with scores 82 and 84 without documentation. Rev 7.1: APPROVED_WITH_EXCEPTION with justification.
- **Magicoder CSS**: Rev 7 missing CSS (21/22). Rev 7.1: 22/22 including CSS.
- **Nemotron-Pivot allocation**: Rev 7 counted 100M in both pretrain and agent without documenting. Rev 7.1: documented as intentional repeated exposure.
- **SHA256SUMS**: Rev 7 only top-level (31 entries). Rev 7.1: recursive (26 entries including audit_scripts/).
- **Token budget arithmetic**: Rev 7 claimed 13.56B planned but only 2.56B unique. Rev 7.1: clearly separates planned vs unique.

### New defects discovered
- TB-009 malformed CSV row (18 cols instead of 17)
- Language coverage TOTAL row (14 cols instead of 15)
- Domain coverage TOTAL row (14 cols instead of 13)
- Token budget TOTAL rows (16 cols instead of 17)
- gen_sha256.ps1 not recursive
- inventory.py hardcoded path
- inventory.py JSONL as JSON
- token_count.py no structured fields
- deduplicate.py lowercases code
- deduplicate.py empty MinHash signatures
- deduplicate.py loads all into RAM
- licence_audit.py unsafe partial match
- validate.py false pass

---

## 4. Compliant Core (9 Selected + 1 Reserve)

| ID | Source | Stage | Licence | Score | Decision | Tokens (provisional) |
|---|---|---|---|---:|---|---:|
| REV71-PT-001 | FineWeb-Edu | base_pretrain | ODC-By | 93 | APPROVED | 8.58B pool, 1.2B alloc |
| REV71-PT-002 | OpenWebMath | base_pretrain | ODC-By | 90 | APPROVED | 15.0B pool, 1.85B alloc |
| REV71-AG-001 | SWE-Gym | agent | MIT | 87 | APPROVED | 9.3M (full) |
| REV71-AG-002 | OpenHands-SFT | agent | MIT | 91 | APPROVED | 1.4M (full) |
| REV71-AG-003 | Code-Feedback | agent | Apache-2.0 | 85 | APPROVED | 85.9M pool, 70M alloc |
| REV71-AG-004 | Nemotron-Pivot | agent | CC-BY-4.0 | 82 | APPROVED_WITH_EXCEPTION | 159.8M pool, 100M alloc |
| REV71-PO-001 | Magicoder-OSS | sft | MIT | 91 | APPROVED | 42.3M (full) |
| REV71-PO-002 | NuminaMath-CoT | sft | Apache-2.0 | 84 | APPROVED_WITH_EXCEPTION | 844.6M pool, 40M alloc |
| REV71-PO-003 | HelpSteer2 | preference | CC-BY-4.0 | 89 | APPROVED | 8.1M (full) |
| REV71-PO-004 | oasst1 | sft | Apache-2.0 | 76 | RESERVE | 26.1M (not allocated) |

---

## 5. Token Accounting

### Unique Corpus Tokens (Single Primary Category)

| Source | Primary Category | Unique Tokens (est.) |
|---|---|---:|
| FineWeb-Edu | web_technical_english | 8.58B |
| OpenWebMath | computational_mathematics | 15.0B |
| Nemotron-Pivot | terminal_commands_long_horizon | 159.8M |
| SWE-Gym | software_engineering | 9.3M |
| OpenHands-SFT | software_engineering | 1.4M |
| Code-Feedback | error_recovery_terminal | 85.9M |
| Magicoder-OSS | programming_instruction | 42.3M |
| NuminaMath-CoT | computational_mathematics | 844.6M |
| HelpSteer2 | preference_optimization | 8.1M |
| **Total Unique** | | **~23.7B** |

### Training Exposure (Planned Allocations)

| Stage | Target | Planned | Fill % |
|---|---:|---:|---:|
| Base Pretrain | 15.0B | 4.02B (naive) / ~2.56B (unique primary) | 17-27% |
| Agent Adaptation | 500M | 180.7M | 36% |
| SFT | 300M | 82.3M (oasst1 now reserve) | 27% |
| Preference | 100M | 8.1M | 8% |

---

## 6. Remaining Shortfalls

| Gap | Tokens Needed | Status |
|---|---:|---|
| Multilingual code (22 langs) | 8.0B | No source; The Stack v2 gated |
| Cybersecurity | 0.9B | No source |
| CS foundations | 1.5B | Unmeasured in web/math |
| Software engineering | 1.4B | Only 10.7M available |
| OS foundations | 1.5B | Only terminal trajectories |
| Repository maintenance | 1.0B | Only SWE env specs |
| Professional work | 0.8B | Only 34M (chat + preference) |
| Long-horizon execution | 0.5B | Only 161M |
| Scientific research | 0.6B | Only 350M (math) |
| Computational math | 0.9B | 390M allocated |
| Advanced tech English | 0.7B | 1.35B (over-allocated) |
| General foundations | 0.8B | 800M (FineWeb-Edu) |

---

## 7. Files Created/Changed

### New Files (Rev 7.1)
- `MICROCORE_REV7_1_DATASET_REGISTRY.jsonl` (canonical registry, 10 entries)
- `MICROCORE_REV7_1_BASE_PRETRAIN_SELECTED.csv` (2 entries)
- `MICROCORE_REV7_1_AGENT_ADAPTATION_SELECTED.csv` (4 entries)
- `MICROCORE_REV7_1_SFT_SELECTED.csv` (2 entries)
- `MICROCORE_REV7_1_PREFERENCE_SELECTED.csv` (1 entry)
- `MICROCORE_REV7_1_REJECTED_DATASETS.csv` (41 entries)
- `MICROCORE_REV7_1_UNVERIFIED_CANDIDATES.csv` (24 entries)
- `MICROCORE_REV7_1_TOKEN_BUDGET.csv` (18 rows)
- `MICROCORE_REV7_1_LANGUAGE_COVERAGE.csv` (23 rows)
- `MICROCORE_REV7_1_DOMAIN_COVERAGE.csv` (14 rows)
- `MICROCORE_REV7_1_LICENCE_AUDIT.csv` (24 rows)
- `MICROCORE_REV7_1_SAMPLE_AUDIT.csv` (12 rows)
- `MICROCORE_REV7_1_ACCESS_TESTS.csv` (38 rows)
- `MICROCORE_REV7_1_SOURCE_EVIDENCE_REGISTER.csv` (39 rows)
- `MICROCORE_REV7_1_DEDUPLICATION_STATS.csv` (20 rows)
- `MICROCORE_REV7_1_FORENSIC_FINDINGS_REGISTER.csv` (24 findings)
- `MICROCORE_REV7_1_EXECUTIVE_SUMMARY.md`
- `MICROCORE_REV7_1_MASTER_AUDIT_REPORT.md`
- `MICROCORE_REV7_1_FINAL_VALIDATION.md`
- `MICROCORE_REV7_1_CHANGELOG.md`
- `tests.py` (27 tests)
- Fixed audit scripts (inventory.py, licence_audit.py, token_count.py, deduplicate.py, validate.py, gen_sha256.py)
- `SHA256SUMS.txt` (recursive, 26 files)

### Modified Files
- `MICROCORE_REV7_1_DATASET_REGISTRY.jsonl` (CSS added to Magicoder, oasst1 set to RESERVE)

---

## 8. Test Results

```
Tests passed: 27
Tests failed: 0
Total: 27
ALL TESTS PASSED
```

Validation: `Errors: 0`

---

## 9. Final Training-Readiness Verdict

**PARTIALLY_READY**

The compliant core (9 selected sources, all passing hard gates) can support pilot experiments and SFT. However, fundamental gaps prevent full MICROCORE training:

1. No MICROCORE tokenizer (all counts provisional)
2. No multilingual code corpus (8B token gap)
3. No cybersecurity source (0.9B token gap)
4. Cross-deduplication not performed
5. Subsampling methods undefined
6. 20 of 22 languages at 0% coverage

**NOT_TRAINING_READY** for production MICROCORE training.

---

*End of Master Audit Report*
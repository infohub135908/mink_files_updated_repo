# MICROCORE Revision 7.1 — Executive Summary

**Audit Date:** 2026-11-17  
**Model Target:** 750M parameters, 15B base-pretraining tokens (20:1 ratio)  
**Auditor:** Kilo (independent forensic review + engineering repair)

---

## Key Improvements Over Rev 7

| Area | Rev 7 | Rev 7.1 | Change |
|---|---|---|---|
| CSV serialization | Malformed (language tags as unquoted commas) | **Fixed** (JSON-array quoted lists) | Critical fix |
| Quality threshold enforcement | Not enforced (scores 82, 84 selected) | **Enforced** (APPROVED_WITH_EXCEPTION documented) | Governance fix |
| oasst1 status | Inconsistent (JSONL=RESERVE, SFT CSV=selected) | **Consistent** (RESERVE everywhere) | Consistency fix |
| CSS in Magicoder | Missing (21/22 langs) | **Fixed** (22/22 langs) | Language fix |
| Scala in manifests | Present in Rev 6 data | **Purged** (22 langs only) | Compliance fix |
| SHA256SUMS | Top-level only (missed nested scripts) | **Recursive** (all files including audit_scripts/) | Integrity fix |
| Inventory script | Hardcoded D:/code/microcore path | **Portable** (argparse, pathlib) | Portability fix |
| Inventory script | Treated JSONL as JSON | **JSONL line-by-line parsing** | Correctness fix |
| Dedup script | Lowercased source code | **Case-preserving by default** | Correctness fix |
| Dedup script | Empty MinHash signatures | **Short records return None** | Safety fix |
| Token count script | Bounded shuffle, single field | **Structured fields, tokenizer reuse, checkpoint** | Capability fix |
| Licence audit | Partial-match unsafe | **Conservative exact classification** | Safety fix |
| Validation script | 0 errors (false pass) | **18 checks, 0 errors** | Rigor fix |
| Tests | None | **27 automated tests, all passing** | Quality fix |
| Canonical registry | None | **JSONL with 10 entries** | Architecture fix |

---

## Compliant Core (9 Selected + 1 Reserve)

| Stage | Sources | Licences | Tokens (provisional) |
|---|---|---|---|
| **Pretrain** | FineWeb-Edu, OpenWebMath | ODC-By, ODC-By | 1.55B (of 15B target) |
| **Agent** | SWE-Gym, OpenHands-SFT, Code-Feedback, Nemotron-Pivot | MIT, MIT, Apache-2.0, CC-BY-4.0 | 180.7M (of 500M target) |
| **SFT** | Magicoder-OSS, NuminaMath-CoT | MIT, Apache-2.0 | 82.3M (of 300M target) |
| **Preference** | HelpSteer2 | CC-BY-4.0 | 8.1M (of 100M target) |
| **Reserve** | oasst1 (score 76/100) | Apache-2.0 | 26.1M |

---

## Honest Assessment

**The 15B base-pretraining target is not met. The verified compliant corpus provides ~2.56B unique tokens (17% of target) after single-primary-category assignment.**

Critical gaps remain:
- **No multilingual code source** (8B target, 0 tokens) — The Stack v2 gated
- **No cybersecurity source** (0.9B target, 0 tokens)
- **20 of 22 languages at 0%** base pretrain coverage
- **No MICROCORE tokenizer** — all counts provisional
- **Cross-dedup not run** — true unique tokens unknown

---

## Final Training-Readiness Verdict

**PARTIALLY_READY** — Some eligible data exists (9 selected sources, all passing hard gates), but fundamental gaps remain:

1. No MICROCORE tokenizer (all counts provisional)
2. No multilingual code corpus (8B token gap)
3. No cybersecurity source (0.9B token gap)
4. Cross-deduplication not performed
5. Subsampling methods undefined
6. 20 of 22 languages at 0% coverage

**NOT_TRAINING_READY** for full MICROCORE training. The compliant core can support pilot experiments only.

---

*End of Executive Summary*
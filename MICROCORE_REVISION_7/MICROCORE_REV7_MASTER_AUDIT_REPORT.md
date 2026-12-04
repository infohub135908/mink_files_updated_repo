# MICROCORE Revision 7 — Master Audit Report

**Audit date:** 2026-11-17
**Auditor:** Kilo (independent forensic review)
**Model target:** 750M parameters, ~15B base-pretraining tokens (20:1 ratio)
**Working directory:** D:\code\microcore
**Output directory:** D:\code\microcore\MICROCORE_REVISION_7\

---

## 1. Executive Summary

This Revision 7 audit is a **complete forensic reconstruction and independent validation** of the Revision 6 MICROCORE dataset selection. All 10 Revision 6 input files (4 CSVs, 6 Markdown reports) were inventoried, hashed, parsed, and cross-checked against primary evidence (Hugging Face API, datasets-server, dataset cards, papers).

**Bottom-line finding:** The Revision 6 "final selection" of 12 sources **does not pass the project's own hard exclusion rules** (§6 of the Rev 7 specification). Two of the four pretrain sources (Wikipedia CC-BY-SA-3.0, Stack Exchange CC-BY-SA-4.0) carry share-alike licences that the specification explicitly excludes without documented legal review — and no such review exists. Together these two sources represent **1.4B of 2.95B pretrain tokens (47.5%)**.

After applying all hard gates (access, licensing, provenance, privacy, quality), only **8 of 12 Revision 6 sources remain compliant**, yielding:

| Stage | Rev 6 Budget | Rev 7 Compliant Budget | Shortfall vs. Rev 7 Target |
|---|---:|---:|---:|
| Base Pretrain | 2.95B | **1.55B** | **13.45B (90%)** |
| Agent Adaptation | 180.7M | **180.7M** | **319.3M (64%)** |
| SFT | 108.5M | **108.5M** | **191.5M (64%)** |
| Preference | 8.1M | **8.1M** | **91.9M (92%)** |

**Critical gaps:**
- **No permissively-licensed multilingual code corpus** for base pretrain (8B target, 0 tokens secured)
- **No defensive cybersecurity source** (0.9B target, 0 tokens)
- **21 of 22 programming languages have ZERO code tokens** in base pretrain
- **Cross-source deduplication not run** — all token counts are pre-dedup estimates
- **No MICROCORE tokenizer exists** — all counts use provisional tiktoken cl100k_base

---

## 2. Input Inventory

| File | Format | Size | SHA256 | Status |
|---|---|---:|---|---|
| MICROCORE_PRETRAIN_DATASETS.csv | CSV | 6,582 | 5E8B6A2D587E140DC0DC09ADB0863D952BAF20790827E29461DC7F7C80129E22 | Parsed (4 sources) |
| MICROCORE_PRETRAIN_AUDIT_REPORT.md | Markdown | 10,457 | D0513E5962053B094D59766335AB3130C2C48ADE6B3F7109A41AF309D831FC9E | Parsed |
| MICROCORE_POSTTRAIN_DATASETS.csv | CSV | 5,560 | 5F1F269D58B29026E34ED7F17D9ED4932717CB4E002D923B4DF99DEDCC30793D | Parsed (4 sources) |
| MICROCORE_POSTTRAIN_AUDIT_REPORT.md | Markdown | 8,222 | 0BC7176FA00137B5AB35D1452CCEBC6921DC538E31BDCC0CE01A32678BEA0294 | Parsed |
| MICROCORE_MASTER_DATASET_AUDIT_REPORT.md | Markdown | 28,967 | 043B641EEF7F308FA0C4E953DCC5C2A38D18A1C39151B93048AB74E9E109113B | Parsed |
| MICROCORE_AGENT_ADAPTATION_DATASETS.csv | CSV | 7,313 | 5B1D097900136884DA02DA65AE11CA1FA1E001E38C20D1CE0AFBA13D6A89DDD0 | Parsed (4 sources) |
| MICROCORE_AGENT_ADAPTATION_AUDIT_REPORT.md | Markdown | 11,318 | 0579ED20AE8A4A1248CAF44ADEFD6F77FDB809D9E0B9D2C2D45B64C5361AE6BC | Parsed |
| MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md | Markdown | 8,550 | 14D3A8AC599622EE99EF3A385DDC5CBCA434F983E285BC9E788DAB54448D0E06 | Parsed |
| MICROCORE_STACKEXCHANGE_SAMPLE_STATS.csv | CSV | 997 | 25EF1786EC0C672066DC79ED90F5D82369E2CA36C83BB2C97BA7CC244E34D9EF | Parsed (23 langs) |
| MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv | CSV | 1,654 | 266B62C59A88357C87C5D89F7BEC04AA12217A30B85CE0709015DBB6363D78F7 | Parsed (23 langs) |
| MICROCORE_STACKEXCHANGE_TAG_VALIDATION.json | JSON | 46,022 | 7DCC9C0CB1686B58D4B884A9B32C6097F7CAA25F18EB5E63A8D2EF9EF53E8893 | Parsed (687 Qs) |

All original Revision 6 files are **preserved read-only**. No input files were modified.

---

## 3. Forensic Audit Findings (Summary)

See `MICROCORE_REV7_REV6_FORENSIC_REVIEW.md` for complete details. Key findings:

### 3.1 Licence Violations (Hard Gate Failures)
| Source | Licence | Rule Violated | Budget Impact |
|---|---|---|---|
| Wikipedia 20231101.en | CC-BY-SA-3.0 | §6.3 share-alike exclusion | 0.15B pretrain tokens |
| stack-exchange-preferences | CC-BY-SA-4.0 | §6.3 share-alike exclusion | 1.25B pretrain tokens |

No documented legal review exists for either. Both were marked `APPROVED_WITH_RESTRICTIONS` in CSV but treated as fully approved in budget tables.

### 3.2 Stack Exchange Language Validation Discrepancies
Two incompatible precision systems:
- **sample_stats.csv cross_precision**: classifier precision on 275K rows (C++: 0.089, Go: 0.133)
- **language_estimates.csv precision**: different values (C++: 0.700, Java: 0.517) — methodology undocumented

The 690-question tag validation (30/lang) yields overall 47.2% tag-match rate but per-language precision not traceable. Per-language token estimates have **no defensible confidence intervals**.

### 3.3 Scala Contamination
Revision 6 includes Scala as a 23rd language (1.5M tokens in Stack Exchange estimates). The Rev 7 specification explicitly lists **22 languages only** and states "Do not add Scala." All Scala entries must be removed.

### 3.4 Agent Dataset Mischaracterization
- SWE-Gym: 2,438 **environment specs**, not trajectories (correct in CSV, but budget tables conflate)
- Nemotron Pivot: 31,111 **decision-point samples** from 2,716 trajectories — 100M budget is for samples
- "4,700 verified trajectories" claim double-counts SWE-Gym env specs

### 3.5 Stale Recommendations in Reports
Multiple reports present historical (rev 4/5) recommendations as if current: Tulu-3, OpenMathInstruct-2, SWE-smith, hermes-fc-v1, Nemotron-Terminal-Corpus — all excluded at rev 6 but still described in "recommended" sections without clear "SUPERSEDED" labels.

---

## 4. Rev 7 Compliant Selection (8 Sources)

| ID | Source | Stage | Licence | Measured Tokens (cl100k) | Planned Allocation |
|---|---|---|---|---:|---:|
| REV7-PT-001 | FineWeb-Edu (sample-10BT) | base_pretrain | ODC-By | 8.58B | 1.20B |
| REV7-PT-002 | OpenWebMath | base_pretrain | ODC-By | 15.0B | 0.35B |
| REV7-AG-001 | SWE-Gym | agent_adaptation | MIT | 9.3M | 9.3M |
| REV7-AG-002 | OpenHands-SFT-Trajectories | agent_adaptation | MIT | 1.4M | 1.4M |
| REV7-AG-003 | Code-Feedback | agent_adaptation | Apache-2.0 | 85.9M | 70M |
| REV7-AG-004 | Nemotron-RL-Agentic-Terminal-Pivot-v1 | agent_adaptation | CC-BY-4.0 | 159.8M | 100M |
| REV7-PO-001 | Magicoder-OSS-Instruct-75K | sft | MIT | 42.3M | 42.3M |
| REV7-PO-002 | NuminaMath-CoT | sft | Apache-2.0 | 844.6M | 40M |
| REV7-PO-003 | HelpSteer2 | preference | CC-BY-4.0 | 8.1M | 8.1M |
| REV7-PO-004 | oasst1 | sft | Apache-2.0 | 26.1M | 26.1M |

**Total compliant:** 10 sources (2 pretrain, 4 agent, 3 SFT, 1 preference)

---

## 5. Domain Coverage Assessment

See `MICROCORE_REV7_DOMAIN_COVERAGE.csv` and `MICROCORE_REV7_DOMAIN_COVERAGE_REPORT.md`.

| Domain | Target | Available | Coverage | Status |
|---|---:|---:|---:|---|
| python_programming | 2.5B | 42M | 1.7% | WEAK |
| operating_systems | 1.5B | 160M | 10.7% | PARTIAL |
| terminal_commands | 1.0B | 160M | 16.0% | PARTIAL |
| computer_science | 1.5B | 0 (unmeasured) | 0% | MISSING |
| cybersecurity | 1.0B | 0 | 0% | **MISSING — CRITICAL** |
| software_engineering | 1.5B | 11M | 0.7% | WEAK |
| repository_maintenance | 1.0B | 11M | 1.1% | WEAK |
| scientific_research_computing | 0.8B | 350M | 43.8% | PARTIAL |
| professional_work | 0.8B | 34M | 4.3% | WEAK |
| long_horizon_execution | 0.5B | 161M | 32.2% | PARTIAL |
| recovery_from_failure | 0.5B | 246M | 49.1% | PARTIAL |
| advanced_technical_english | 0.8B | 1.35B | 169% | STRONG (over-allocated) |
| computational_mathematics | 1.0B | 390M | 39.0% | PARTIAL |

**Only 2 of 13 domains (technical English, computational math) have meaningful coverage.** Cybersecurity is completely absent.

---

## 6. Language Coverage Assessment

See `MICROCORE_REV7_LANGUAGE_COVERAGE.csv` and `MICROCORE_REV7_22_LANGUAGE_COVERAGE_REPORT.md`.

| Language | Target | Allocated | Coverage |
|---|---:|---:|---:|
| Python | 1.0B | 42M | 4.2% |
| JavaScript | 750M | 0 | 0% |
| TypeScript | 650M | 0 | 0% |
| C++ | 600M | 0 | 0% |
| Java | 500M | 0 | 0% |
| C | 450M | 0 | 0% |
| Go | 400M | 0 | 0% |
| Rust | 400M | 0 | 0% |
| C# | 400M | 0 | 0% |
| SQL | 350M | 0 | 0% |
| Bash | 300M | 160M | 53.3% |
| PHP | 250M | 0 | 0% |
| HTML | 250M | 0 | 0% |
| Kotlin | 180M | 0 | 0% |
| R | 180M | 0 | 0% |
| YAML | 170M | 0 | 0% |
| Ruby | 150M | 0 | 0% |
| CSS | 150M | 0 | 0% |
| Swift | 150M | 0 | 0% |
| Dart | 120M | 0 | 0% |
| Lua | 100M | 0 | 0% |
| MATLAB | 100M | 0 | 0% |
| **TOTAL (22 langs)** | **7.6B** | **202M** | **2.7%** |

**21 of 22 languages have ZERO code tokens in base pretrain.** Only Bash has partial coverage (via Terminal-Pivot trajectories, not source files).

---

## 7. Token Budget Validation

See `MICROCORE_REV7_TOKEN_BUDGET_AND_YIELD_REPORT.md` and `MICROCORE_REV7_TOKEN_BUDGET.csv`.

All token counts use **provisional tiktoken cl100k_base** tokenizer. The MICROCORE tokenizer does not exist yet — this is a **blocking dependency** for final counts.

Cross-source deduplication **has not been run**. All "final_usable_tokens" in manifests are pre-dedup estimates. Actual unique tokens will be lower.

No token is counted twice within a single source's allocation, but cross-source overlap is unmeasured (e.g., FineWeb-Edu ∩ OpenWebMath, SWE-Gym ∩ OpenHands, Code-Feedback ∩ Magicoder-OSS).

---

## 8. Unverified Candidates (21 Sources)

See `MICROCORE_REV7_UNVERIFIED_CANDIDATES.csv`. Highest-priority candidates for gap-filling:

| Priority | Candidate | Target Gap | Blockers |
|---|---|---|---|
| CRITICAL | The Stack v2 | 8B multilingual code | Gate + SWH agreement + language_stats.csv |
| CRITICAL | stackv2_edu_filtered | 2.5B educational code | License tag confirmation |
| HIGH | FineWeb (full) | General web pretrain | MICROCORE filtering pipeline needed |
| HIGH | Dolmino subsets | Technical web mix | Per-subset license verification |
| HIGH | GitHub permissive crawl | 22-language code | Per-repo license detection pipeline |
| MEDIUM | Nemotron-Terminal-Corpus | Terminal interaction | Full inspection + token sample |
| MEDIUM | Tulu-3 SFT | General instruction | Per-subset license verification |
| MEDIUM | Proof-Pile-2 | Math/scientific | Per-source license audit |

---

## 9. Rejection Log

See `MICROCORE_REV7_REJECTED_DATASETS.csv` (48 entries) and `MICROCORE_REV7_REJECTION_LOG.jsonl`.

Key rejection categories:
- **LICENCE_SHARE_ALIKE** (2): Wikipedia, Stack Exchange
- **LICENCE_NC** (2): oi-uae/cyber-security, no_robots
- **GATED_ACCESS** (5): The Stack v2, xLAM, lmsys-chat-1m, cybersec-master, stackv2_edu_filtered (license unclear)
- **SYNTHETIC_CONTENT** (17): Magicoder-Evol, OpenMathInstruct-2, MetaMathQA, WizardLM, Fenrir, SWE-smith, hermes-fc-v1, glaive-fc-v2, ToolACE, orca-agentinstruct, AgentInstruct, Nemotron-Terminal-Synthetic, WebInstructSub, SmolTalk, Cosmopedia, UltraFeedback (GPT-4 provenance), etc.
- **LICENCE_SUBSET_LEVEL** (4): Dolmino, Tulu-3, SmolTalk, Proof-Pile-2
- **EVAL_QUARANTINE** (3): SWE-bench_Verified, Terminal-Bench, OSWorld
- **COPYRIGHT_DMCA** (1): The Pile

---

## 10. Outstanding Dependencies & Blockers

| Blocker | Impact | Resolution Path |
|---|---|---|
| No MICROCORE tokenizer | All token counts provisional | Build tokenizer from representative 22-language + domain sample |
| Cross-dedup not run | True unique token count unknown | Implement MinHash + exact hash pipeline |
| No multilingual code source | 8B token gap (53% of pretrain) | Clear The Stack v2 gate OR build permissive GitHub crawl |
| No cybersecurity source | 0.9B token gap (6% of pretrain) | Find permissive cyber source (NVD/CVE docs, OWASP, Juliet, etc.) |
| Scala in Rev 6 data | Contaminates language accounting | Remove all Scala entries from Rev 7 manifests |
| Legal review for CC-BY-SA | 1.4B tokens excluded | Document review or accept exclusion |
| Subsample methods undefined | 70M/100M/40M allocations arbitrary | Design stratified subsampling for each |

---

## 11. File Manifest

All outputs in `D:\code\microcore\MICROCORE_REVISION_7\`:

### Reports
- `MICROCORE_REV7_MASTER_AUDIT_REPORT.md` (this file)
- `MICROCORE_REV7_EXECUTIVE_SUMMARY.md`
- `MICROCORE_REV7_REV6_FORENSIC_REVIEW.md`
- `MICROCORE_REV7_DATASET_SELECTION_JUSTIFICATIONS.md`
- `MICROCORE_REV7_DOMAIN_COVERAGE_REPORT.md`
- `MICROCORE_REV7_22_LANGUAGE_COVERAGE_REPORT.md`
- `MICROCORE_REV7_TOKEN_BUDGET_AND_YIELD_REPORT.md`
- `MICROCORE_REV7_LICENCE_AND_PROVENANCE_REPORT.md`
- `MICROCORE_REV7_ACCESS_AND_INTEGRITY_REPORT.md`
- `MICROCORE_REV7_DEDUPLICATION_REPORT.md`
- `MICROCORE_REV7_UNRESOLVED_SHORTFALLS.md`
- `MICROCORE_REV7_CHANGELOG.md`

### CSV Manifests
- `MICROCORE_REV7_BASE_PRETRAIN_SELECTED.csv` (2 sources)
- `MICROCORE_REV7_AGENT_ADAPTATION_SELECTED.csv` (4 sources)
- `MICROCORE_REV7_SFT_SELECTED.csv` (3 sources)
- `MICROCORE_REV7_PREFERENCE_SELECTED.csv` (1 source)
- `MICROCORE_REV7_REJECTED_DATASETS.csv` (48 sources)
- `MICROCORE_REV7_UNVERIFIED_CANDIDATES.csv` (21 sources)
- `MICROCORE_REV7_SOURCE_EVIDENCE_REGISTER.csv` (39 evidence records)
- `MICROCORE_REV7_DATASET_SAMPLE_AUDIT.csv` (12 sample audits)
- `MICROCORE_REV7_LICENCE_AUDIT.csv` (24 licence audits)
- `MICROCORE_REV7_ACCESS_TESTS.csv` (38 access tests)
- `MICROCORE_REV7_LANGUAGE_COVERAGE.csv` (22 languages + total)
- `MICROCORE_REV7_DOMAIN_COVERAGE.csv` (13 domains)
- `MICROCORE_REV7_TOKEN_BUDGET.csv` (18 budget lines)
- `MICROCORE_REV7_DEDUPLICATION_STATS.csv` (20 dedup analyses)

### JSONL / Integrity
- `MICROCORE_REV7_DATASET_MANIFEST.jsonl`
- `MICROCORE_REV7_REJECTION_LOG.jsonl`
- `MICROCORE_REV7_AUDIT_CONFIG.json`
- `MICROCORE_REV7_SHA256SUMS.txt`

### Audit Scripts
- `audit_scripts/` (to be created)

---

## 12. Conclusion

The Revision 6 selection **cannot be used as-is** for MICROCORE training. It violates the project's own hard licensing rules, contains no multilingual code foundation, has no cybersecurity coverage, and covers only 1 of 22 programming languages in base pretrain.

**Revision 7 delivers:** A clean, hard-gate-compliant core of 10 sources (1.55B pretrain + 180.7M agent + 116.5M post-train) with full provenance, but **massive shortfalls** against the 15B/500M/300M/100M targets.

**Next steps must prioritize:**
1. Build MICROCORE tokenizer
2. Clear The Stack v2 gate or build permissive GitHub code crawl
3. Identify permissive cybersecurity sources
4. Run cross-source deduplication
5. Design stratified subsampling for all "subsample" allocations

**The 15B target is not met. The honest shortfall is 13.45B pretrain tokens (90%).** This report documents that shortfall transparently rather than concealing it with ineligible sources.

---

*End of Master Audit Report*
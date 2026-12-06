# MINK AI — Final Dataset Qualification, Global Deduplication & Token Accounting

## Mission Verdict: `BLOCKED` (Phase G Authoritative MINK Tokenizer Vocabulary Missing)

**Blocker summary**: `D:\code\mink\mink_final_validation\reports\TOKENIZER_AUDIT.md` (`Status: BLOCKED`), `D:\code\mink\tokenizer\configs\vocabulary\model_integration_contract.json` (`mink_hbt_synthetic_v512.json is not approved for MINK training`), and `D:\code\mink\tokenizer\reports\mission_b_finalization\b3_vocabulary_decision.md` (`Final MINK vocabulary lock: DEFERRED`) prove that no finalized production MINK tokenizer vocabulary exists yet.
Under strict mission rules (Sections 3.1, 11.2, 14, 16, 19), neither `cl100k_base` nor unapproved synthetic v512 vocabularies may be substituted. Consequently, **`MINK_FINAL_UNIQUE_DATASET_CORPUS.csv` contains 0 accepted rows** (`accepted = 0`, all Phase-A-through-F qualified corpora recorded honestly as `PENDING_TOKENIZATION`), while complete content inspection, privacy/secret scanning, and 4-level global SQLite deduplication have been executed and accounted in UTF-8 bytes (`FastByteBPETokenizer` base-byte length, clearly marked **provisional non-vocab**) ready for immediate tokenization once a MINK vocabulary is locked.

## Candidate Reconciliation (`130 = 0 + excluded + unresolved`)
- **Original candidates audited**: 130
- **Canonical source families**: 100
- **Finally accepted (Phase L complete incl. MINK tokenization)**: 0
- **Excluded (hard gate failures / eval quarantine / duplicates)**: 46
- **Unresolved (`PENDING_TOKENIZATION` + `PENDING_FULL_DOWNLOAD`)**: 84

### Classification Breakdown
| Final Classification | Count |
|---|---:|
| `EXCLUDED_AUTHENTICATION_REQUIRED` | 3 |
| `EXCLUDED_CONSENT_REQUIRED` | 12 |
| `EXCLUDED_DUPLICATE` | 4 |
| `EXCLUDED_HTTP_FAILURE` | 1 |
| `EXCLUDED_IRRELEVANT` | 3 |
| `EXCLUDED_LICENSE` | 2 |
| `EXCLUDED_LICENSE_UNCLEAR` | 10 |
| `EXCLUDED_LOW_QUALITY` | 7 |
| `EXCLUDED_UNAVAILABLE` | 4 |
| `PENDING_FULL_DOWNLOAD` | 42 |
| `PENDING_TOKENIZATION` | 42 |

## Phase-F-Complete Fully Deduplicated & Scanned Subcorpus (`PENDING_TOKENIZATION`)
- **Datasets 100% downloaded, scanned & globally deduplicated**: 42
- **Raw records inspected**: 8,292,432
- **Quality-filtered retained records**: 8,154,098
- **Globally unique retained records**: 6,973,883
- **Records with secrets/credentials safely redacted (`[REDACTED_*]`)**: 2,809
- **Provisional UTF-8 bytes (raw -> unique retained)**: 46,169,426,953 -> 44,592,208,994 bytes (44.592 GB unique technical text)

| Pre-Tok Rank | ID | Dataset | Domain | Unique Rows | Unique UTF-8 MB | Uniqueness Ratio | Quality Score | License |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `MINK-AG-002` | SWE-rebench-openhands-trajectories | Coding Agent Harness | 67,075 | 16180.46 | 1.0000 | 97 | `CC-BY-4.0` |
| 2 | `MINK-CODE-006` | Common Pile: Ubuntu IRC Support Logs | Operating systems | 216,152 | 5291.65 | 1.0000 | 91 | `CC0-1.0 / Public-Domain` |
| 3 | `MINK-AG-004` | Longtail-SWE-trajectories | Coding Agent Harness | 6,653 | 4672.90 | 0.9997 | 99 | `CC-BY-4.0` |
| 4 | `MINK-CODE-003` | Common Pile: Stack v2 HTML Filtered | Software engineering | 1,672,283 | 4513.96 | 0.9995 | 87 | `Permissive-BlueOak-Multi` |
| 5 | `MINK-AG-003` | SWE-agent-trajectories | Coding Agent Harness | 79,979 | 4465.30 | 0.9996 | 93 | `CC-BY-4.0` |
| 6 | `MINK-SCI-014` | NuminaMath-CoT & NuminaMath-1.5 | Computational mathematics and scientific research | 1,748,909 | 2307.29 | 0.9935 | 86 | `Apache-2.0` |
| 7 | `MINK-CODE-015` | OpenCoder SFT Stage 2 | Software engineering | 435,061 | 1070.89 | 0.9995 | 88 | `MIT` |
| 8 | `MINK-CODE-019` | BigCode CommitPackFT | Software engineering | 624,477 | 978.33 | 0.9777 | 96 | `MIT` |
| 9 | `MINK-GEN-016` | SlimOrca (MICROCORE Unverified) | Computer science | 517,977 | 902.34 | 1.0000 | 75 | `MIT` |
| 10 | `MINK-SEC-004` | CVE Vulnerability Catalogue (NVD) | Cybersecurity | 433,155 | 764.99 | 1.0000 | 93 | `CC0-1.0` |
| 11 | `MINK-GEN-004` | HelpSteer2 & HelpSteer3 | Professional technical work | 87,299 | 413.51 | 0.4466 | 85 | `CC-BY-4.0` |
| 12 | `MINK-GEN-003` | Code-Feedback (MICROCORE REV71-PO-004) | Software engineering | 66,383 | 391.06 | 1.0000 | 88 | `Apache-2.0` |
| 13 | `MINK-GEN-015` | UltraFeedback (MICROCORE Unverified) | Professional technical work | 63,952 | 350.41 | 0.9999 | 75 | `MIT` |
| 14 | `MINK-SCI-007` | OpenSciReasoning Chemistry 20K | Computational chemistry | 40,819 | 280.82 | 0.9965 | 87 | `CC-BY-4.0` |
| 15 | `MINK-AG-014` | CodeActInstruct (code-act) | Coding Agent Harness | 75,498 | 261.15 | 0.9301 | 92 | `Apache-2.0` |
| 16 | `MINK-AG-005` | SWE-rebench-V2 | Software engineering | 31,885 | 259.67 | 0.9951 | 93 | `CC-BY-4.0` |
| 17 | `MINK-SEC-003` | Cybersecurity Dataset Fenrir v2.1 | Cybersecurity | 46,669 | 233.63 | 0.5477 | 86 | `Apache-2.0` |
| 18 | `MINK-SEC-002` | Trendyol Cybersecurity Instruction Tuning | Cybersecurity | 53,201 | 192.92 | 1.0000 | 91 | `Apache-2.0` |
| 19 | `MINK-GEN-002` | Magicoder-OSS-Instruct-75K & Evol-Instruct-110K | Software engineering | 75,197 | 170.70 | 0.4101 | 84 | `MIT AND Apache-2.0` |
| 20 | `MINK-SCI-004` | HPC-Instruct | Computational mathematics and scientific research | 121,430 | 161.54 | 0.9999 | 90 | `MIT` |
| 21 | `MINK-AG-011` | SWE-smith (Core & Go verified MIT) | Software engineering | 59,099 | 145.31 | 0.4997 | 93 | `MIT` |
| 22 | `MINK-GEN-005` | OpenAssistant oasst1 & oasst2 | Professional technical work | 276,911 | 108.24 | 0.2374 | 76 | `Apache-2.0` |
| 23 | `MINK-AG-017` | R2E-Gym-Subset | Software engineering | 4,578 | 101.28 | 1.0000 | 90 | `Apache-2.0` |
| 24 | `MINK-AG-013` | daVinci-Agency | Coding Agent Harness | 239 | 86.29 | 0.9994 | 98 | `MIT` |
| 25 | `MINK-LOW-008` | Linux Command Datasets (mecha-org, manpages, linux_man_pages_library, bash-commands, nl2bash-custom) | Terminal and command-line | 28,631 | 55.42 | 0.9989 | 83 | `Apache-2.0 AND MIT` |
| 26 | `MINK-AG-019` | SWE-Gym/OpenHands-SFT-Trajectories & SWE-Gym | Coding Agent Harness | 2,929 | 49.54 | 1.0000 | 92 | `MIT` |
| 27 | `MINK-LOW-002` | LLM4Binary/decompile-ghidra-100k | Assembly / Low-level systems | 56,825 | 48.49 | 0.6563 | 95 | `MIT` |
| 28 | `MINK-LOW-005` | MegaBites-AI/Windows-powershell & RevoGen/powershell-compat | Terminal and command-line | 4,316 | 40.56 | 0.5127 | 95 | `MIT AND CC0-1.0` |
| 29 | `MINK-LOW-006` | NickIBrody/powershell-code-corpus | Terminal and command-line | 4,517 | 36.12 | 0.9749 | 91 | `Multi-SPDX-Filtered` |
| 30 | `MINK-AG-009` | Nemotron-RL-Agentic-Terminal-Pivot-v1 | Terminal and command-line | 31,109 | 35.62 | 1.0000 | 97 | `CC-BY-4.0` |
| 31 | `MINK-CODE-005` | Common Pile: Python Enhancement Proposals (PEPs) | Professional technical work | 655 | 11.32 | 1.0000 | 90 | `CC0-1.0 / Public-Domain` |
| 32 | `MINK-LOW-007` | InterCode-ALFA / NL2SH-ALFA | Terminal and command-line | 38,447 | 2.97 | 0.9734 | 93 | `MIT` |
| 33 | `MINK-SCI-009` | Computational Physics Corpus | Computational physics | 105 | 1.50 | 0.7860 | 89 | `MIT` |
| 34 | `MINK-LOW-009` | Muni.cz Shell Commands Dataset | Terminal and command-line | 275 | 1.45 | 1.0000 | 92 | `CC-BY-4.0` |
| 35 | `MINK-CODE-023` | IBM/Project_CodeNet Tooling Repo | Computer science | 237 | 1.31 | 0.9971 | 78 | `Apache-2.0` |
| 36 | `MINK-SCI-021` | pdebench/PDEBench Simulation Code Repo | Computational physics | 234 | 0.71 | 0.9991 | 90 | `MIT-With-Exceptions` |
| 37 | `MINK-LOCAL-001` | MINK Local Licensed Source Corpus | Software engineering | 8 | 0.67 | 1.0000 | 84 | `(PSF-2.0 AND BSD-3-Clause AND MIT AND Apache-2.0) AND GPL-2.0` |
| 38 | `MINK-SCI-005` | HPC Fortran-to-C++ | Computational mathematics and scientific research | 313 | 0.64 | 0.9982 | 92 | `MIT` |
| 39 | `MINK-SEC-011` | AuditLogsBench (aanand300/auditlogsbench) | Cybersecurity | 114 | 0.59 | 0.8833 | 86 | `MIT` |
| 40 | `MINK-SCI-008` | Deep-Principle Computational Chemistry | Computational chemistry | 271 | 0.41 | 1.0000 | 86 | `MIT` |
| 41 | `MINK-SCI-025` | fastai/numerical-linear-algebra | Computational mathematics and scientific research | 16 | 0.21 | 1.0000 | 93 | `CC-BY-4.0` |
| 42 | `MINK-SCI-010` | Greengenes Computational Genomics | Computational biology | 0 | 0.00 | 0.0000 | 82 | `BSD-3-Clause` |

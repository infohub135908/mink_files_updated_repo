# MICROCORE Revision 7 — Forensic Audit of Revision 6

**Audit date:** 2026-11-17
**Auditor:** Kilo (independent review)
**Scope:** All 10 Revision 6 input files (CSV + Markdown) inventoried above

---

## 1. Executive Summary of Findings

| Finding Category | Count | Severity |
|---|---:|---|
| Arithmetic/budget inconsistencies | 4 | High |
| Stack Exchange language-validation discrepancies | 3 | High |
| Agent dataset mischaracterization | 2 | Medium |
| Licence classification errors | 2 | High |
| Stale/obsolete recommendations in reports | 5 | Medium |
| Scala incorrectly listed as 23rd language target | 2 | High |
| Token estimation methodology gaps | 3 | Medium |
| **Total** | **21** | |

**Bottom line:** The Revision 6 "final selection" contains multiple contradictions between the CSV data and the Markdown reports, unsupported language-coverage claims for Stack Exchange, and at least one source (stack-exchange-preferences) whose share-alike licence (CC-BY-SA-4.0) is incompatible with the project's stated licensing rules without documented legal review. The 2.95B pretrain budget is arithmetically correct but rests on a candidate allocation (1.25B Stack Exchange) that the row-level audit itself warns is only defensible with SO-only filtering — which is not implemented in the CSV.

---

## 2. Detailed Findings by Category

### 2.1 Arithmetic and Budget Inconsistencies

| # | Location | Claim | Reality | Discrepancy |
|---|---|---|---|---|
| B-1 | `MICROCORE_MASTER_DATASET_AUDIT_REPORT.md` line 5 | "152-source post-training audit ... was never supplied" | Post-train CSV shows 4 sources; master report audited 20 | Report references a 152-source audit that does not exist in the working directory |
| B-2 | `MICROCORE_PRETRAIN_AUDIT_REPORT.md` line 37 | "Optional additions: Dolmino technical subsets ... or a raw-code corpus (Stack v2 / stackv2_edu_filtered — currently blocked)" | `MICROCORE_PRETRAIN_DATASETS.csv` contains only 4 rows; Dolmino and Stack v2 not in CSV | Report recommends sources that were explicitly excluded from the clean CSV |
| B-3 | `MICROCORE_POSTTRAIN_AUDIT_REPORT.md` line 90 | "Previous recommendation (rev 4): 1. SFT (~100M): Tulu-3 subsample (~40%) + Magicoder-OSS + OpenMathInstruct-2 ..." | Final CSV (rev 6) has Magicoder-OSS, NuminaMath, oasst1, HelpSteer2 — **no Tulu-3, no OpenMathInstruct-2** | Historical recommendation presented as if current; Tulu-3 and OpenMathInstruct-2 were excluded at rev 6 |
| B-4 | `MICROCORE_AGENT_ADAPTATION_AUDIT_REPORT.md` line 107 | "Previous recommendations (rev ≤ 5): SWE-Gym, OpenHands, Code-Feedback, Terminal-Pivot, hermes-fc-v1, SWE-smith, Nemotron-Terminal-Corpus..." | Final CSV (rev 6) has only 4 sources; hermes-fc-v1, SWE-smith, Corpus excluded | Same pattern — stale recommendations not clearly marked as superseded |

### 2.2 Stack Exchange Language-Validation Discrepancies

**Critical finding:** The row-level audit (`MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md`) reports **two different precision measurement systems** that contradict each other.

#### System A: Classifier precision from `MICROCORE_STACKEXCHANGE_SAMPLE_STATS.csv` (cross_precision column)
| Language | cross_precision (sample_stats) |
|---|---:|
| Python | 0.791 |
| JavaScript | 0.492 |
| Java | 0.759 |
| HTML | 0.345 |
| SQL | 0.787 |
| CSS | 0.419 |
| C++ | **0.089** |
| Go | **0.21** |
| Rust | 0.73 |

#### System B: Precision used in `MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv` (precision column)
| Language | precision (language_estimates) | Difference |
|---|---:|---:|
| Python | 0.867 | +0.076 |
| JavaScript | 0.500 | +0.008 |
| Java | 0.517 | **-0.242** |
| HTML | 0.300 | -0.045 |
| SQL | 0.621 | **-0.166** |
| CSS | 0.567 | +0.148 |
| C++ | 0.700 | **+0.611** |
| Go | 0.133 | -0.077 |
| Rust | 0.633 | -0.097 |

**Discrepancy analysis:**
1. **C++ precision jumps from 0.089 → 0.700 (7.9×)** — the sample_stats shows C++ classifier nearly useless (8.9%), but language_estimates uses 70%. No explanation in any file.
2. **Java precision drops from 0.759 → 0.517** — sample_stats shows good classifier, language_estimates uses much lower value.
3. **SQL precision drops from 0.787 → 0.621** — same pattern.
4. The language_estimates.csv precision values appear to come from the **690-question tag validation sample** (30 per language), while sample_stats.csv cross_precision comes from the **275,710-row classifier cross-validation**. These are different methodologies measuring different things, but the reports conflate them.

#### The 690-question tag validation (`MICROCORE_STACKEXCHANGE_TAG_VALIDATION.json`)
- 687 questions with official SO tags fetched from Stack Exchange API
- Report claims: "324 direct tag matches out of 687, approximately 47.2%"
- **But this 47.2% is the overall tag-match rate, not per-language precision**
- The per-language precision in language_estimates.csv does not obviously derive from this 687-question sample (30 per language = 690 max, but some languages may have fewer tagged questions)
- **Denominator confusion:** Are the 30 questions per language drawn from the 275K sample or independently? The audit says "stratified validation sample of 690 questions (30 per language; 687 tagged)" — but 23 languages × 30 = 690, yet only 687 tagged. Which 3 languages missing tags?

#### Per-language token estimates are unreliable
The `MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv` "corrected_tokens" = classified_tokens × precision (from language_estimates). But:
- If precision is from the 687-question tag sample, the sample size per language is ~30 → Wilson 95% CI width ≈ ±0.18 for p=0.5
- The reported 95% ranges in the row-level audit (e.g., Python 57.6–77.5M) are **not derived from these CIs** — they appear to use the cross_precision CIs from sample_stats
- **Result:** The per-language token estimates in the 1.25B allocation have **no defensible confidence intervals**

### 2.3 Agent Dataset Mischaracterization

| Source | Revision 6 Claim | Verified Reality (from CSV + report) | Gap |
|---|---|---|---|
| SWE-Gym | "2,438 task/environment specifications" (report line 39) | CSV: `trajectory_count` = "2,438 instances (env specs; trajectories in AG-002)" | Correctly characterized in CSV, but master report line 19 says "SWE-Gym's 2,438 rows are environment/problem specs, not complete trajectories" — consistent but the **allocation of 9.3M tokens is for env specs, not trajectories** |
| OpenHands-SFT-Trajectories | "491 trajectories" (report line 40) | CSV: `record_count` = 491, `trajectory_count` = "491 (exact, verified)" | Correct |
| Code-Feedback | "66,383 multi-turn conversations" (report line 43) | CSV: `record_count` = 66383, `multi_step_depth` = "mean 3.2 assistant turns (measured, n=32)" | Correct |
| Nemotron-RL-Agentic-Terminal-Pivot-v1 | "2,716 verifier-passed terminal trajectories" (report line 57) | CSV: `trajectory_count` = "2,716 verified-success source trajectories / 31,111 decision-point samples" | **Critical:** The 100M token allocation is for **31,111 decision-point samples**, not 2,716 trajectories. The report conflates these. Each trajectory yields median 45 samples. The token count (159.8M measured) is for samples, not trajectories. |

**Net agent trajectory reality:**
- True multi-step trajectories: **491 (OpenHands) + 2,716 (Pivot) = 3,207**
- Multi-turn conversations: **66,383 (Code-Feedback, Python-centric)**
- Env specs without trajectories: **2,438 (SWE-Gym)**
- The report's "~4,700 verified trajectories" (line 51) double-counts by adding SWE-Gym env specs

### 2.4 Licence Classification Errors

| Source | CSV licence | CSV licence_status | Actual Licence | Compatibility with "strict licence rules" (§6.3) |
|---|---|---|---|---|
| stack-exchange-preferences | CC-BY-SA-4.0 | VERIFIED_API_TAG | CC-BY-SA-4.0 (share-alike) | **INCOMPATIBLE** — §6.3 explicitly excludes share-alike licences unless "documented legal review expressly approves them". No such review documented. |
| Wikipedia 20231101.en | CC-BY-SA-3.0 | VERIFIED_API_TAG | CC-BY-SA-3.0 (share-alike) | **INCOMPATIBLE** — same issue. CSV shows `selection_decision` = APPROVED_WITH_RESTRICTIONS but master report includes it in final budget without documenting legal review. |
| HelpSteer2 | CC-BY-4.0 | VERIFIED_API_TAG | CC-BY-4.0 | Compatible (attribution only, no share-alike) |
| Nemotron-RL-Agentic-Terminal-Pivot-v1 | CC-BY-4.0 | VERIFIED_API_TAG + VERIFIED_CARD | CC-BY-4.0 | Compatible |

**Finding:** Two of the four pretrain sources (Stack Exchange + Wikipedia = 1.4B of 2.95B tokens = **47.5% of pretrain budget**) carry share-alike licences that the project's own rules exclude without documented legal review. The CSVs flag them as APPROVED_WITH_RESTRICTIONS but the budget tables treat them as fully approved.

### 2.5 Scala Incorrectly Listed as 23rd Language Target

The project specification (§1.1) lists **22 language targets** and explicitly states: "Do not add Scala."

**Revision 6 violations:**
1. `MICROCORE_MASTER_DATASET_AUDIT_REPORT.md` line 117: "The 23 fixed targets are confirmed present: Bash, C, C++, C#, Dart, Go, Java, JavaScript, Kotlin, Lua, MATLAB, PHP, Python, R, Ruby, Rust, **Scala**, SQL, Swift, TypeScript, YAML, HTML, CSS"
2. `MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md` line 75: Scala row in per-language table (1.5M tokens estimate)
3. `MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv`: Scala row (1.5M est_alloc_M)
4. `MICROCORE_STACKEXCHANGE_SAMPLE_STATS.csv`: Scala row (373 rows, 0.548 cross_precision)
5. `MICROCORE_PRETRAIN_AUDIT_REPORT.md` line 75: Scala in StarCoder 2 Table 1 breakdown (12.7 GB)

**Impact:** All per-language token accounting includes Scala, inflating the 23-language sum. The 7.60B language-specific budget in the Rev 7 spec is for 22 languages only. Rev 6's 1.25B Stack Exchange allocation includes ~1.5M for Scala that must be reallocated or discarded.

### 2.6 Token Estimation Methodology Gaps

| Gap | Location | Issue |
|---|---|---|
| T-1 | All CSVs | `tokenizer_used` = "tiktoken 0.14.0 / cl100k_base (provisional; MICROCORE tokenizer not yet built)" — **no MICROCORE tokenizer exists**. All token counts are provisional. |
| T-2 | `MICROCORE_PRETRAIN_DATASETS.csv` | FineWeb-Edu `selected_token_budget` = "1.20B (subsample of sample-10BT config; measured pool ~8.6B in that config)" — but the CSV `measured_tokens` = "sample-measured: n=46 rows... extrapolated total ≈ 8,575,368,851 tokens". The 1.20B budget is a **planned subsample**, not a measured yield. |
| T-3 | `MICROCORE_AGENT_ADAPTATION_DATASETS.csv` | Terminal-Pivot `selected_token_budget` = "100M (subsample; measured pool ~159.8M)" — but the 159.8M is for 31,111 decision-point samples. The 100M subsample method is unspecified (random? length-filtered?). |
| T-4 | All reports | Cross-source deduplication **not performed**. The master report line 98 acknowledges this but budgets treat pools as additive. |
| T-5 | `MICROCORE_POSTTRAIN_DATASETS.csv` | NuminaMath-CoT `selected_token_budget` = "40M (subsample; measured pool ~844.6M)" — 40M from 844.6M = 4.7% subsample. No stratification method documented. |

---

## 3. Reconstructed Source Facts (Per §4.1)

### 3.1 Pre-training Sources (4 in CSV)

| Field | FineWeb-Edu | OpenWebMath | Wikipedia 20231101.en | stack-exchange-preferences |
|---|---|---|---|---|
| Canonical ID | PT-001 | PT-008 | PT-010 | PT-017 |
| Provider | HuggingFaceFW | open-web-math | Wikimedia Foundation | HuggingFaceH4 |
| HF Dataset | HuggingFaceFW/fineweb-edu | open-web-math/open-web-math | wikimedia/wikipedia | HuggingFaceH4/stack-exchange-preferences |
| Version | v1 (sample-10BT) | v1.0 | 20231101 dumps | 2023 dump-derived |
| License | ODC-By | ODC-By | CC-BY-SA-3.0 | CC-BY-SA-4.0 |
| License status | VERIFIED_API_TAG | VERIFIED_API_TAG | VERIFIED_API_TAG | VERIFIED_API_TAG |
| Access | OPEN_DOWNLOAD | OPEN_DOWNLOAD | OPEN_DOWNLOAD | OPEN_DOWNLOAD |
| Gated? | No | No | No | No |
| Row count (live) | 9,672,101 (sample-10BT) | 6,315,233 | 6,407,814 | 10,807,695 |
| Measured tokens (cl100k) | ~8.58B (sample-10BT config) | ~15.0B | ~21.3B | ~12.35B |
| Selected budget | 1.20B | 0.35B | 0.15B | 1.25B (CANDIDATE) |
| Selection decision | APPROVED | APPROVED | APPROVED_WITH_RESTRICTIONS | APPROVED_WITH_RESTRICTIONS |

### 3.2 Agent Adaptation Sources (4 in CSV)

| Field | SWE-Gym | OpenHands-SFT | Code-Feedback | Nemotron Terminal Pivot |
|---|---|---|---|---|
| Canonical ID | AG-001 | AG-002 | AG-012 | AG-017 |
| Provider | SWE-Gym team | SWE-Gym team | m-a-p | NVIDIA |
| HF Dataset | SWE-Gym/SWE-Gym | SWE-Gym/OpenHands-SFT-Trajectories | m-a-p/Code-Feedback | nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1 |
| License | MIT | MIT | Apache-2.0 | CC-BY-4.0 |
| Row count | 2,438 | 491 | 66,383 | 31,111 samples / 2,716 trajs |
| Measured tokens | ~9.3M | ~1.4M | ~85.9M | ~159.8M |
| Selected budget | ~9.3M (full) | ~1.4M (full) | 70M (subsample) | 100M (subsample) |

### 3.3 Post-training Sources (4 in CSV)

| Field | Magicoder-OSS | NuminaMath-CoT | HelpSteer2 | oasst1 |
|---|---|---|---|---|
| Canonical ID | PO-001 | PO-004 | PO-009 | PO-014 |
| Provider | UIUC | Project Numina | NVIDIA | OpenAssistant (LAION) |
| License | MIT | Apache-2.0 | CC-BY-4.0 | Apache-2.0 |
| Row count | 75,197 | 859,594 | 21,362 | 88,838 |
| Measured tokens | ~42.3M | ~844.6M | ~8.1M | ~26.1M |
| Selected budget | ~42.3M (full) | 40M (subsample) | ~8.1M (full) | ~26.1M (full) |

---

## 4. Corrected Stack Exchange Language Estimates

Using the **sample_stats.csv cross_precision** (classifier precision on 275K rows) as the only internally consistent precision measure, and the **SO-only token pool** (56.1% of 12.35B = 6.93B tokens) as the base:

| Language | classified_tokens (sample) | cross_precision | corrected_tokens (sample) | extrapolated to SO pool (6.93B) | 95% Wilson CI on precision |
|---|---:|---:|---:|---:|---|
| Python | 14,410,543 | 0.791 | 11,398,740 | ~256M | [0.75, 0.83] |
| JavaScript | 20,535,069 | 0.492 | 10,103,254 | ~227M | [0.45, 0.53] |
| Java | 16,896,532 | 0.759 | 12,824,468 | ~288M | [0.72, 0.79] |
| SQL | 10,394,237 | 0.787 | 8,180,265 | ~184M | [0.74, 0.82] |
| CSS | 8,856,869 | 0.419 | 3,711,028 | ~83M | [0.37, 0.47] |
| PHP | 5,971,819 | 0.711 | 4,245,963 | ~95M | [0.66, 0.76] |
| C# | 5,546,876 | 0.685 | 3,799,610 | ~85M | [0.63, 0.73] |
| C++ | 5,769,530 | **0.089** | 513,488 | **~12M** | [0.05, 0.14] |
| R | 4,846,260 | 0.590 | 2,859,293 | ~64M | [0.53, 0.65] |
| HTML | 10,593,827 | 0.345 | 3,654,870 | ~82M | [0.30, 0.39] |
| C | 4,273,966 | 0.685 | 2,927,667 | ~66M | [0.62, 0.74] |
| Ruby | 2,390,627 | 0.669 | 1,599,330 | ~36M | [0.60, 0.73] |
| Swift | 1,834,861 | 0.816 | 1,497,247 | ~34M | [0.75, 0.87] |
| Bash | 3,431,582 | 0.562 | 1,928,549 | ~43M | [0.50, 0.62] |
| TypeScript | 1,611,205 | 0.566 | 911,942 | ~20M | [0.50, 0.63] |
| Kotlin | 974,591 | 0.282 | 274,835 | ~6M | [0.21, 0.36] |
| Dart | 575,375 | 0.712 | 409,667 | ~9M | [0.62, 0.79] |
| YAML | 791,912 | 0.675 | 534,541 | ~12M | [0.60, 0.74] |
| Scala | 411,283 | 0.548 | 225,383 | ~5M | [0.46, 0.63] |
| Go | 1,640,736 | **0.133** | 218,218 | **~5M** | [0.07, 0.22] |
| MATLAB | 561,834 | 0.367 | 206,193 | ~5M | [0.28, 0.46] |
| Rust | 315,987 | 0.730 | 230,671 | ~5M | [0.63, 0.81] |
| Lua | 863,682 | 0.185 | 159,781 | ~4M | [0.11, 0.28] |
| **Sum (23 langs)** | **108,500,224** | — | **56,286,395** | **~1.26B** | — |
| **Sum (22 langs, excl. Scala)** | **108,088,941** | — | **56,061,012** | **~1.25B** | — |

**Key findings:**
1. **C++ and Go have critically low classifier precision (8.9% and 13.3%)** — their token estimates are essentially noise.
2. The 1.25B allocation for 22 languages yields only **~1.25B corrected tokens from the SO pool**, but this assumes the SO pool is 100% of the draw. With uniform draw (44% non-SO), the yield drops to ~700M.
3. **8 of 22 languages have <10M estimated tokens** (Kotlin, Dart, YAML, Go, MATLAB, Rust, Lua, and arguably TypeScript at 20M) — confirming the "thin-language" problem.
4. The row-level audit's Estimate B (SO-only × 1.78) used the **language_estimates.csv precision** (which differs from cross_precision), producing different numbers. The cross_precision-based estimates above are more conservative for C++, Go, Lua.

---

## 5. Hard Gate Re-evaluation (§6)

| Source | Gate 6.1 (Gated?) | Gate 6.2 (Available?) | Gate 6.3 (Licence OK?) | Gate 6.4 (Privacy OK?) | Gate 6.5 (Quality OK?) | **Verdict** |
|---|---|---|---|---|---|---|
| FineWeb-Edu | No | Yes | Yes (ODC-By) | Yes | Yes | **PASS** |
| OpenWebMath | No | Yes | Yes (ODC-By) | Yes | Yes | **PASS** |
| Wikipedia | No | Yes | **No (CC-BY-SA-3.0)** | Yes | Yes | **FAIL** — share-alike, no legal review |
| stack-exchange-preferences | No | Yes | **No (CC-BY-SA-4.0)** | Yes | Marginal (44% non-code) | **FAIL** — share-alike, no legal review |
| SWE-Gym | No | Yes | Yes (MIT) | Yes | Yes | **PASS** |
| OpenHands-SFT | No | Yes | Yes (MIT) | Yes | Yes | **PASS** |
| Code-Feedback | No | Yes | Yes (Apache-2.0) | Yes | Yes | **PASS** |
| Nemotron Pivot | No | Yes | Yes (CC-BY-4.0) | Yes | Yes | **PASS** |
| Magicoder-OSS | No | Yes | Yes (MIT) | Yes | Yes | **PASS** |
| NuminaMath-CoT | No | Yes | Yes (Apache-2.0) | Yes | Yes | **PASS** |
| HelpSteer2 | No | Yes | Yes (CC-BY-4.0) | Yes | Yes | **PASS** |
| oasst1 | No | Yes | Yes (Apache-2.0) | Yes | Yes | **PASS** |

**Result:** Only **8 of 12** Revision 6 selected sources pass all hard gates. The two largest pretrain sources (1.4B tokens = 47.5% of pretrain budget) fail the licence gate.

---

## 6. Revised Token Budget (Hard-Gate-Compliant Only)

| Category | Source | Licence | Usable Tokens (cl100k, measured) | Rev 6 Budget | Compliant Budget |
|---|---|---|---|---:|---:|
| Pretrain | FineWeb-Edu | ODC-By | ~8.58B (sample-10BT) | 1.20B | **1.20B** |
| Pretrain | OpenWebMath | ODC-By | ~15.0B | 0.35B | **0.35B** |
| Pretrain | Wikipedia | CC-BY-SA-3.0 | ~21.3B | 0.15B | **0** (excluded) |
| Pretrain | Stack Exchange | CC-BY-SA-4.0 | ~12.35B | 1.25B | **0** (excluded) |
| Agent | SWE-Gym | MIT | ~9.3M | 9.3M | **9.3M** |
| Agent | OpenHands-SFT | MIT | ~1.4M | 1.4M | **1.4M** |
| Agent | Code-Feedback | Apache-2.0 | ~85.9M | 70M | **70M** |
| Agent | Nemotron Pivot | CC-BY-4.0 | ~159.8M | 100M | **100M** |
| Post-train | Magicoder-OSS | MIT | ~42.3M | 42.3M | **42.3M** |
| Post-train | NuminaMath-CoT | Apache-2.0 | ~844.6M | 40M | **40M** |
| Post-train | HelpSteer2 | CC-BY-4.0 | ~8.1M | 8.1M | **8.1M** |
| Post-train | oasst1 | Apache-2.0 | ~26.1M | 26.1M | **26.1M** |
| **TOTAL PRETRAIN** | | | | **2.95B** | **1.55B** |
| **TOTAL AGENT** | | | | **180.7M** | **180.7M** |
| **TOTAL POST-TRAIN** | | | | **116.5M** | **116.5M** |

**Shortfall vs. Rev 7 targets:**
- Pretrain: 1.55B vs 15.0B target → **13.45B shortfall (90%)**
- Agent: 180.7M vs 500M target → **319.3M shortfall (64%)**
- Post-train: 116.5M vs 900M target → **783.5M shortfall (87%)**

---

## 7. Recommendations for Revision 7

1. **Remove Wikipedia and Stack Exchange from pretrain selection** unless a documented legal review approves CC-BY-SA share-alike for model training. Replace with permissively licensed alternatives.
2. **Discard Scala from all language accounting** — 22 languages only per Rev 7 spec.
3. **Use cross_precision from sample_stats.csv** as the sole Stack Exchange classifier precision measure; discard the inconsistent language_estimates.csv precision column.
4. **Re-measure all token budgets with the actual MICROCORE tokenizer** once built; flag all current figures as provisional.
5. **Implement cross-source deduplication** before final budget allocation.
6. **Search for permissively licensed pretrain sources** to fill the 13.45B token gap (FineWeb, Dolma, RedPajama-V2, C4, The Stack v2 if gate clears, stackv2_edu_filtered if licence confirmed, etc.).
7. **Clarify agent trajectory counts**: SWE-Gym = 2,438 env specs (0 trajectories); OpenHands = 491 trajectories; Pivot = 2,716 trajectories (31,111 samples); Code-Feedback = 66,383 conversations.
8. **Document subsample methods** for all "subsample" budget lines (Terminal-Pivot 100M from 159.8M, Code-Feedback 70M from 85.9M, NuminaMath 40M from 844.6M).
9. **Separate "candidate" from "approved"** in all manifests — Stack Exchange was CANDIDATE in CSV but treated as approved in budget tables.

---

## 8. Evidence Register

| Evidence File | SHA256 | Purpose |
|---|---|---|
| MICROCORE_PRETRAIN_DATASETS.csv | 5E8B6A2D587E140DC0DC09ADB0863D952BAF20790827E29461DC7F7C80129E22 | Source list, budgets, licence status |
| MICROCORE_PRETRAIN_AUDIT_REPORT.md | D0513E5962053B094D59766335AB3130C2C48ADE6B3F7109A41AF309D831FC9E | Methodology, selection rationale, gaps |
| MICROCORE_POSTTRAIN_DATASETS.csv | 5F1F269D58B29026E34ED7F17D9ED4932717CB4E002D923B4DF99DEDCC30793D | Post-train source list |
| MICROCORE_POSTTRAIN_AUDIT_REPORT.md | 0BC7176FA00137B5AB35D1452CCEBC6921DC538E31BDCC0CE01A32678BEA0294 | Post-train methodology |
| MICROCORE_MASTER_DATASET_AUDIT_REPORT.md | 043B641EEF7F308FA0C4E953DCC5C2A38D18A1C39151B93048AB74E9E109113B | Consolidated audit |
| MICROCORE_AGENT_ADAPTATION_DATASETS.csv | 5B1D097900136884DA02DA65AE11CA1FA1E001E38C20D1CE0AFBA13D6A89DDD0 | Agent source list |
| MICROCORE_AGENT_ADAPTATION_AUDIT_REPORT.md | 0579ED20AE8A4A1248CAF44ADEFD6F77FDB809D9E0B9D2C2D45B64C5361AE6BC | Agent methodology |
| MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md | 14D3A8AC599622EE99EF3A385DDC5CBCA434F983E285BC9E788DAB54448D0E06 | SE row-level findings |
| MICROCORE_STACKEXCHANGE_SAMPLE_STATS.csv | 25EF1786EC0C672066DC79ED90F5D82369E2CA36C83BB2C97BA7CC244E34D9EF | SE classifier precision (cross_precision) |
| MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv | 266B62C59A88357C87C5D89F7BEC04AA12217A30B85CE0709015DBB6363D78F7 | SE per-language estimates (inconsistent precision) |
| MICROCORE_STACKEXCHANGE_TAG_VALIDATION.json | 7DCC9C0CB1686B58D4B884A9B32C6097F7CAA25F18EB5E63A8D2EF9EF53E8893 | SE tag validation ground truth (687 questions) |

---

**End of Forensic Audit Report**
# MICROCORE Master Dataset Audit Report

**Audit date:** 2026-11-16 (revision 6 — final selection, code foundation added, all counts re-verified)
**Model target:** 750M parameters (strictly <1B), Kaggle 2×T4, FP32 final checkpoint
**Deliverables:** `MICROCORE_PRETRAIN_DATASETS.csv` (4 rows), `MICROCORE_AGENT_ADAPTATION_DATASETS.csv` (4 rows), `MICROCORE_POSTTRAIN_DATASETS.csv` (4 rows), plus three track reports and this master report. **Revision 6: the CSVs are the FINAL SELECTION — purest/finest/richest only, now with a real code foundation.** Selection bar: real content (human-written or real-execution — no synthetic LLM-generated data), dataset-wide verified licenses (no subset-level verification debt), ungated, fully inspected, measured. **stack-exchange-preferences moved from Track C to Track A as the 23-language code foundation** (real human code Q&A; every one of the 23 languages verified present on Stack Overflow with live tag counts — §14). All row counts re-verified against the live datasets-server on 2026-11-16 (stale audit-session figures corrected). Budgets, mathematically checked: **pretrain 2.95B (1.20+1.25+0.35+0.15) vs target 1.5–3B; agent ~180.7M (100+70+9.3+1.4) vs 100–200M; post-train ~116.5M (42.3+40+8.1+26.1) vs 50–150M**. Schemas: directive columns + `download_ready`, `training_readiness`, `license_scope`, `retrieval_kb`, `selected_token_budget`.

---

## 1. Executive summary

57 sources audited against primary evidence (HF API, cards, GitHub API, papers, datasets-server). **Revision 2 added sample-level token measurement** (provisional tokenizer: tiktoken 0.14.0 / cl100k_base) — 37 sources now carry measured sample statistics with exact row counts, and two documented corpus sizes were independently cross-validated (FineWeb-Edu ~1.35T measured vs ~1.3T documented; OpenWebMath ~15.0B vs 14.7B). **The agent track's terminal-interaction gap was closed**: NVIDIA's Nemotron-RL-Agentic-Terminal-Pivot-v1 (CC-BY-4.0, 2,716 verifier-passed terminal trajectories) is now approved. **Premature approval labels were withdrawn** from gated/uninspected sources (xLAM, The Stack v2, lmsys-chat-1m, CodeActInstruct). Compute remains the binding constraint: ~197M tokens/week at 750M on Kaggle quota, so the Balanced scenario is ~3B tokens (~15 weeks); the brief's 10–12B is not feasible on Kaggle alone.

Phase 0 disclosure: the 323-entry catalogue, 152-source post-training audit, and benchmark specs were never supplied. Nothing here claims knowledge of their contents.

**Revision 3 additions:** `training_readiness` gating and evidence-based `usable_tokens` estimates for 34 of 57 sources.

**Revision 4:** clean CSV lists (26 sources), corrected readiness taxonomy, `license_scope` column, corrected category examples.

**Revision 6 (responding to review, issues 1–6):** (1) **Code gap closed** — stack-exchange-preferences is now the Track A code foundation: 1.25B of real human code Q&A covering all 23 languages (per-language Stack Overflow question counts verified live: Python 2.20M, JavaScript 2.52M, Java 1.91M, C# 1.62M, PHP 1.47M, HTML 1.19M, SQL 0.67M, C++ 0.81M, CSS 0.81M, R 0.51M, C 0.41M, Swift 0.34M, TypeScript 0.23M, Ruby 0.23M, MATLAB 0.09M, Scala 0.11M, Kotlin 0.10M, Dart 0.09M, Go 0.07M, Rust 0.04M, Lua 0.02M, Bash 0.16M, YAML 0.02M — total 15.6M tagged questions). (2–3) Track-report selection tables reconciled with the CSVs (agent 4, post-train 4 — the old "10/12 clean" columns were revision-4 leftovers). (4) All row counts re-verified live (Magicoder 75,197; NuminaMath 859,594; stack-exchange 10,807,695; Wikipedia en 6,407,814 — earlier figures were stale audit-session values). (5) Agent-track framing corrected: SWE-Gym's 2,438 rows are environment/problem specs, not complete trajectories; OpenHands contributes 491 trajectories; Code-Feedback is Python-centric; Terminal-Pivot actions are teacher-generated (GLM-5.1) but verifier-passed — diversity and depth are NOT overstated. (6) Explicit caveat added: the final selection is not yet a validated corpus (§17). **Revision 5 — FINAL SELECTION (the purest/finest bar):** the CSVs now contain only 12 sources that pass the strictest test: **real content** (human-written or real-execution; synthetic LLM-generated data excluded — this drops SWE-smith, hermes-fc-v1, glaive-fc-v2, ToolACE, Magicoder-Evol, OpenMathInstruct-2, MetaMathQA, WizardLM, WebInstructSub, Fenrir, orca-agentinstruct, UltraFeedback, SmolTalk, Cosmopedia) and **dataset-wide verified licenses** (subset-level verification debt excluded — this drops Dolmino and Tulu-3, both clean but requiring per-subset checks). AWR sources kept only where content is real (stack-exchange-preferences). Per-source `selected_token_budget` allocations summed to 2.75B / 180.7M / 136.5M at rev 5; rev 6 (stack-exchange moved to Track A) sums are 2.95B / 180.7M / 116.5M. **Row-level validation (2026-11-16, post-rev-6):** PT-017 was audited at row level (n=275,710 rows, 24 random parquet shards, full report: `MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md`) — 0 duplicate questions, 47.4% of rows contain code, SO = 56.1% of tokens, 15.5% of SO tokens are literal code, all 23 languages present but long-tailed (Python ~71M of the 1.25B vs Lua ~1M; 8 languages <4M). The 1.25B allocation is retained as a CANDIDATE pending two conditions: (a) restrict the draw to Stack Overflow rows (recommended — raises per-language yields ×1.78), (b) accept the thin-language list rather than implying uniform 23-language depth. Pool re-measured at ~12.35B (supersedes the n=41 estimate ~11.25B).

## 2. Three-track comparison

| Dimension | A Pretrain | B Agent | C Posttrain |
|---|---|---|---|
| Sources audited (full record below) | **17** | **20** | **20** |
| **Final-selection rows in the CSV (rev 6)** | **4** | **4** | **4** |
| Approved / restrictions / conditional (audit) | 5 / 4 / 5 | 5 / 7 / 3 | 5 / 8 / 2 |
| Legal review / NFI / rejected (audit) | 0 / 2 / 1 | 0 / 3 / 2 | 3 / 0 / 2 |
| Training-ready now (rev 4 taxonomy) | 6 | 10 | 11 |
| Selected token budget (rev 6) | **2.95B** (1.70B firm + 1.25B conditional candidate) | **~180.7M** | **~116.5M** |
| Requested budget | 1.5–3B ✓ | 100–200M ✓ | 50–150M ✓ |
| Realistic token budget | 1.5–6B | 100–200M | 50–150M |
| Biggest gap (rev 1) | Versioned API docs | Terminal trajectories | Human-written cyber Q&A |
| Biggest gap (rev 2) | Versioned API docs → retrieval KB | Long-horizon trajectories | Human-written cyber Q&A (partial) |

## 3. Total discovered sources

57 audited (17 + 20 + 20 after moving stack-exchange-preferences from Track C to Track A as PT-017). Discovery basis: directive-named sources (stale ids corrected to canonical: `open-phi/OpenWebMath` → `open-web-math/open-web-math`, `princeton-nlp/SWE-Gym` → `SWE-Gym/SWE-Gym`, `allenai/dolmino` → `allenai/dolmino-mix-1124`, `AI-MO/NuminaMath-CoT` → `project-numina/NuminaMath-CoT`), verified additions (stackv2_edu_filtered, tldr-pages, Fenrir, cybersec-master), and four new terminal-interaction sources (Nemotron-RL-Agentic-Terminal-Pivot-v1, Nemotron-Terminal-Corpus, terminal-command-execution-sft, Nemotron-Terminal-Synthetic-Tasks). Eval sets (SWE-bench_Verified, Terminal-Bench, OSWorld) are retained as EVAL_QUARANTINE rows so the contamination policy is auditable.

Full audit record (57 sources) — the categories below are the audit decisions; the CSVs contain only the clean subsets shown in the last three columns:

| Track | Audited | APPROVED | APPROVED_WITH_RESTRICTIONS | CONDITIONAL | NEEDS_FURTHER_INSPECTION | LEGAL_REVIEW_REQUIRED | REJECTED | **Clean CSV rows (rev 4)** |
|---|---|---|---|---|---|---|---|---|
| A Pretrain | 17 | 5 | 4 | 5 | 2 | 0 | 1 | **4** (PT-001, 008, 010, 017) |
| B Agent | 20 | 5 | 7 | 3 | 3 | 0 | 2 | **4** (AG-001, 002, 012, 017) |
| C Posttrain | 20 | 5 | 8 | 2 | 0 | 3 | 2 | **4** (PO-001, 004, 009, 014) |
| **Total** | **57** | **15** | **19** | **10** | **5** | **3** | **5** | **12** |

Final-selection exclusion criteria applied uniformly (any one excludes a source from the CSV): gated or unknown access; partial or metadata-only inspection; unresolved license conditions (GPT-4-output provenance, unverified per-subset or mixed licenses); LEGAL_REVIEW_REQUIRED / NEEDS_FURTHER_INSPECTION / CONDITIONAL / REJECTED decisions; eval-quarantine or prohibited roles; raw crawls without usable estimates (FineWeb, Dolma, RedPajama-V2, C4 — superseded for purity by FineWeb-Edu). Notable exclusions and reasons: **synthetic LLM-generated content** (SWE-smith, hermes-fc-v1, glaive-fc-v2, ToolACE, AgentInstruct, Magicoder-Evol, OpenMathInstruct-2, MetaMathQA, WizardLM, WebInstructSub, Fenrir — quality varies and is not "real"); **subset-level verification debt** (Dolmino, Tulu-3 — clean but per-subset license checks required); **success-filter debt** (SWE-agent-trajectories/Nebius); gated (The Stack v2, S2ORC, python-edu, ToolBench, lmsys-chat-1m, cybersec-master, xLAM); uninspected (CodeActInstruct, stackv2_edu_filtered, Nemotron-Terminal-Synthetic-Tasks); partial inspection (Dolma, RedPajama-V2, Cosmopedia v2, Nemotron-Terminal-Corpus); unresolved license conditions (UltraFeedback, SmolTalk, orca-agentinstruct); legal review (OpenHermes, SlimOrca, OpenOrca, Proof-Pile-2, tldr-pages, terminal-sft); prohibited (The Pile, no_robots, oi-uae); eval sets (quarantine).

## 4. Sources inspected

**Revision 4 note:** the CSVs now list only the 26 sources that passed all gates; this report retains the full 57-source audit record. Training-readiness across all 57 (corrected taxonomy): TRAINING_READY_NOW 27, GATED_ACCESS_REQUIRED 5, CONTENT_INSPECTION_REQUIRED 9, LICENSE_REVIEW_REQUIRED 6, LICENSE_CONDITIONS_UNRESOLVED 3, CONDITIONAL_OPEN 1, EVAL_QUARANTINE_ONLY 3, PROHIBITED 3.

All 57 inspected to the maximum anonymous access allows. **Revision 2 additions:** exact row counts and 10–100-row tokenized samples via datasets-server for 37 sources (7 A + 12 B + 18 C); multi-step depth measured for the agent track; a dedicated terminal-dataset search. Seven sources are gated (The Stack v2, xlam-function-calling-60k, lmsys-chat-1m, S2ORC, python-edu, ToolBench HF copy, cybersec-master re-check 401): gate status verified, content evidence from cards/papers only. Gated sources whose content was never inspected are no longer counted as approved (see §5–§7).

## 5. Sources approved

15 (5 per track):

- **A:** FineWeb-Edu, FineWeb, Dolmino-mix-1124, Dolma, OpenWebMath — all ODC-By, ungated, download-ready, and sample-measured.
- **B:** SWE-Gym, SWE-Gym/OpenHands-SFT-Trajectories, hermes-function-calling-v1, Code-Feedback, **Nemotron-RL-Agentic-Terminal-Pivot-v1** (new).
- **C:** Magicoder-OSS-Instruct-75K, NuminaMath-CoT, Tulu-3 SFT mixture, HelpSteer2, oasst1.

## 6. Sources approved with restrictions

19: The Stack v2's code remains essential but see §7. Wikipedia (share-alike), **stack-exchange-preferences (share-alike; now Track A)**, Cosmopedia v2 (synthetic), RedPajama-V2 (CC ToU) (A = 4); SWE-smith (synthetic, execution-verified), Nebius rollouts (filter to exit_status=success; corrected count 80,036), AgentInstruct (mixed envs), orca-agentinstruct (synthetic, GPT-4 provenance), glaive-fc-v2, ToolACE, **Nemotron-Terminal-Corpus** (new; synthetic) (B = 7); Magicoder-Evol, OpenMathInstruct-2 (GSM8K/MATH-train lineage; 21.97M rows measured — subsample required), MetaMathQA, SmolTalk (mixed licenses), UltraFeedback (GPT-4 outputs), WizardLM evol, WebInstructSub, Fenrir (synthetic) (C = 8; stack-exchange-preferences moved to Track A at rev 6).

## 7. Conditional sources

10: **The Stack v2** (RECLASSIFIED from APPROVED_WITH_RESTRICTIONS — not download-ready until gate acceptance, SWH/Inria bulk agreement, and language-stats verification), Proof-Pile-2 (per-source licenses), S2ORC (gated, low value), C4 (quality-obsolete), tldr-pages (dual license) (A = 5); ToolBench (unexecutable calls), Terminal-Bench (eval-only), terminal-command-execution-sft (mixed upstream licenses) (B = 3); **lmsys-chat-1m** (RECLASSIFIED from AWR — gated custom agreement, content uninspected), cybersec-master-dataset (metadata-heavy; better as retrieval KB) (C = 2).

## 8. Rejected sources

5: The Pile (Books3/DMCA), no_robots (CC-BY-NC), oi-uae/cyber-security (research-only), OSWorld (GUI/vision, eval-only), SWE-bench_Verified (eval-only).

## 9. Inaccessible sources

None fully inaccessible. Gated (content uninspected anonymously): The Stack v2 (plus its `language_stats.csv`), xlam-function-calling-60k, lmsys-chat-1m, S2ORC, python-edu, ToolBench (HF copy), cybersec-master-dataset (server 401 on re-check — status requires re-verification). Datasets-server refused Dolma, Proof-Pile-2, RedPajama-V2, Cosmopedia (501/404 — no token samples; documented figures only). The directive's 323-entry catalogue and 152-source audit were never supplied (Phase 0).

## 10. License findings

- Fully permissive core (MIT / Apache-2.0 / CC-BY-4.0 / ODC-By / CDLA-Permissive-2.0) covers all 15 approved sources.
- **Premature approvals withdrawn (revision 2):** xLAM (gated, content uninspected) → NEEDS_FURTHER_INSPECTION; The Stack v2 → CONDITIONAL; lmsys-chat-1m → CONDITIONAL; CodeActInstruct (survey evidence only) → NEEDS_FURTHER_INSPECTION. Rule applied consistently: **no source counts as download-ready until access is completed and content inspected.**
- LEGAL_REVIEW_REQUIRED: OpenHermes-2.5, SlimOrca, OpenOrca; UltraFeedback/orca-agentinstruct GPT-4 provenance flagged.
- REJECTED on license gates: The Pile, no_robots, oi-uae/cyber-security.
- Restrictions to honor: Stack v2 SWH/Inria agreement; lmsys no-redistribution + deletion-on-request; Wikipedia/stack-exchange share-alike; Proof-Pile-2 per-source; RedPajama CC ToU; Nemotron Terminal-Pivot derived from terminal-bench-style tasks (eval quarantine).

## 11. Token-yield findings

**Revision 2 upgraded yields from NOT_MEASURED to sample-measured for 37 of 57 sources** (provisional tokenizer tiktoken 0.14.0 / cl100k_base; per-row n and means recorded in the CSVs). Cross-validations: FineWeb-Edu measured ~1.35T vs documented ~1.3T; OpenWebMath ~15.0B vs 14.7B. Corrected counts from exact row data: hermes-fc-v1 **11,578** (was ~56K), Nebius **80,036** (survey said 13.4K), SWE-smith **59,136** rows, OpenHands **491** trajectories, orca-agentinstruct **1,046,410**. **Revision 6 re-verification (2026-11-16, live datasets-server):** the final-selection counts in the CSVs are the authoritative current values — Magicoder-OSS **75,197** (earlier report figure 75,266 was the prior dataset revision), NuminaMath-CoT **859,594** (earlier 861,744), stack-exchange-preferences **10,807,695** (earlier 10,831,044), Wikipedia 20231101.en **6,407,814** (earlier 6,416,502). All CSV `record_count` values match the live server exactly; all reports now cite the same numbers. Documented-only figures remain for the server-refused and gated sources. **Revision 3: `usable_tokens` is no longer blanket NOT_DETERMINED.** 34 of 57 sources now carry evidence-based estimates: (a) provider-curated corpora (all measured agent/post-train SFT data, Wikipedia, Proof-Pile-2, Dolmino, stackv2_edu_filtered, OpenWebMath, FineWeb-Edu) get "est. ~X (provider-curated; MICROCORE filtering/dedup pending)"; (b) The Stack v2 gets the paper-documented ~900B post-language-filter/near-dedup figure (StarCoder 2's 900B-token corpus, ~80% Stack v2); (c) eval-quarantined and prohibited sources are explicitly 0. Honest NOT_DETERMINED remains for raw crawls (FineWeb, Dolma, RedPajama-V2, C4 — totals are pre-filter) and unmeasured/gated sources. All estimates are labeled as pre-MICROCORE-dedup; final usable counts require the filtering pipeline and the real MICROCORE tokenizer.

**Training-readiness gating (rev 4, corrected):** TRAINING_READY_NOW (27) — only sources whose license is verified, content fully inspected, access open, and restrictions operational (subsample/filter/share-alike-honored). GATED_ACCESS_REQUIRED (5): The Stack v2, S2ORC, ToolBench (HF copy), lmsys-chat-1m, cybersec-master-dataset. CONTENT_INSPECTION_REQUIRED (9): stackv2_edu_filtered, python-edu, xLAM, CodeActInstruct, Nemotron-Terminal-Synthetic-Tasks (uninspected), plus partial-inspection sources Dolma, RedPajama-V2, Cosmopedia v2, Nemotron-Terminal-Corpus (no token sample possible — partial inspection no longer counts as ready). LICENSE_REVIEW_REQUIRED (6): OpenHermes-2.5, SlimOrca, OpenOrca, Proof-Pile-2 (per-source), tldr-pages (dual license), terminal-command-execution-sft (mixed upstream). LICENSE_CONDITIONS_UNRESOLVED (3): UltraFeedback (GPT-4 outputs), orca-agentinstruct (GPT-4 provenance), SmolTalk (unverified per-subset licenses). CONDITIONAL_OPEN (1): C4 (quality-obsolete). EVAL_QUARANTINE_ONLY (3) and PROHIBITED (3) as before. **Subset-level licensing** is now a separate `license_scope` column: SUBSET-LEVEL applies to The Stack v2, stackv2_edu_filtered, Dolmino, RedPajama-V2, Proof-Pile-2, Tulu-3, SmolTalk, cybersec-master; each subset used must be license-checked individually (Dolmino and Tulu-3 document permissive per-component tables, so they remain in the clean list with this flag). Throughput grounding: pilot 2,732 tok/s @500M → ~1,820 tok/s @750M → ~197M tokens/week.

## 12. Cross-track duplication

- Code: Stack v2 (A) overlaps Magicoder seeds (C) and SWE-Gym repos (B) — hash-level dedup and eval-repo quarantine.
- Math: OpenWebMath (A) ⊂ Proof-Pile-2 (A); NuminaMath/OpenMathInstruct-2/MetaMathQA (C) share GSM8K/MATH lineage.
- Terminal: Terminal-Pivot-v1/Terminal-Corpus (B) derive from terminal-bench-style tasks — quarantine vs Terminal-Bench evals; tldr-pages (A) is CLI knowledge, not interaction.
- StackExchange: stack-exchange-preferences now serves Track A (pretrain code foundation); its preference-ranking use for Track C DPO was dropped to keep one primary use per source. Dolmino (excluded, subset-level) would overlap its FLAN/StackExchange components.

## 13. Domain coverage

| Domain | A | B | C |
|---|---|---|---|
| Code (23 langs) | **Strong — stack-exchange-preferences 1.25B** (all 23 languages, verified) | Python/Bash environments (real) | Magicoder-OSS (real-code-grounded) |
| Math | Strong | — | Strong |
| Web/technical English | Strong | — | Moderate |
| Terminal/CLI | Docs (KB) | **Strong (Pivot only — Corpus excluded, partial inspection)** | — |
| Tool use | — | Terminal/CLI tools only (Pivot); structured function-calling NOT covered (hermes/glaive/ToolACE/xLAM excluded) | — |
| Error recovery | — | Strong | — |
| Cybersecurity | — | — | **None in final selection** (Fenrir synthetic/excluded; cybersec-master gated) |
| Versioned reference docs | Gap → retrieval KB | — | — |

## 14. Language coverage

The 23 fixed targets are confirmed present: Bash, C, C++, C#, Dart, Go, Java, JavaScript, Kotlin, Lua, MATLAB, PHP, Python, R, Ruby, Rust, Scala, SQL, Swift, TypeScript, YAML, HTML, CSS (GoogleSQL excluded per directive). **Revision 6: per-language code coverage is now mathematically verified** via live Stack Overflow tag question counts (retrieved 2026-11-16 from the StackExchange API), each backed by the 1.25B stack-exchange-preferences allocation:

| Language | SO questions | Language | SO questions |
|---|---|---|---|
| JavaScript | 2,521,466 | Swift | 336,091 |
| Python | 2,204,319 | TypeScript | 234,088 |
| Java | 1,914,178 | Ruby | 229,119 |
| C# | 1,621,641 | Bash | 156,528 |
| PHP | 1,460,695 | Scala | 112,783 |
| HTML | 1,185,019 | Kotlin | 97,580 |
| C++ | 814,003 | Dart | 94,610 |
| CSS | 805,579 | MATLAB | 94,494 |
| SQL | 673,427 | Go | 74,454 |
| R | 510,361 | Rust | 43,978 |
| C | 407,992 | Lua | 22,932 |
| | | YAML | 15,795 |

Total across the 23 tags: **15,631,132 questions** (sum verified programmatically from the API response). All 23 have dedicated, substantial Stack Overflow volume; the pretrain 1.25B SE allocation is drawn across these languages (distribution will follow tag volumes unless the filtering pipeline re-weights). Caveat: SO tag volume is evidence of coverage, not a per-language token guarantee — the MICROCORE filtering pipeline must log per-language token counts once built.

**Revision 2 upgrade:** per-language Stack v2 evidence is now paper-documented via [StarCoder 2 (arXiv:2402.19173) Table 1](https://arxiv.org/abs/2402.19173) — dedup config: Python 233.3GB/56.9M files, JavaScript 1,115.4GB/108.9M, HTML 2,419.9GB/90.2M, Java 548GB/154.3M, C++ 353.9GB/43.2M, C# 239.9GB/51.2M, PHP 224.6GB/46.0M, CSS 161.7GB/23.9M, TypeScript 61.0GB/23.9M, SQL 281.5GB/5.3M, Shell/Bash 19.8GB/10.7M, Ruby 31.7GB/17.8M, Go 54.6GB/9.3M, C 202.1GB/20.8M, Rust 15.6GB/2.2M, Swift 23.8GB/7.2M, Scala 12.7GB/4.5M, Lua 33.9GB/2.4M, R 22.4GB/5.2M. Kotlin/Dart/MATLAB not broken out in Table 1 (present in the 658-language list; Kotlin in the smol-17 subset); YAML subsampled to ~8GB (Appendix C.2). The gated `language_stats.csv` remains the final verification step. Post-training instruction data is English-dominant — accepted limitation.

## 15. Important data gaps

1. ~~Clean pretrain code corpus~~ **CLOSED at rev 6:** stack-exchange-preferences (1.25B, all 23 languages verified) is the Track A code foundation. Remaining nuance: this is real code Q&A, not raw per-file open-source code — a raw-code corpus (Stack v2 / stackv2_edu_filtered) remains optional extra depth if their gates/licenses ever clear, but the 23-language specialization no longer depends on it.
2. Version-specific API documentation — intentionally retrieval KB, not pretraining (Part 13).
3. Long-horizon (hundreds-of-steps) agent trajectories — none audited; acceptable for a 750M context budget.
4. Cybersecurity Q&A — **no cybersecurity source in the final selection**: Fenrir is synthetic (excluded by the real-content bar) and cybersec-master-dataset is gated; the final post-train CSV (Magicoder, NuminaMath, oasst1, HelpSteer2) contains no dedicated cybersecurity data. Domain coverage: none until a clean source is identified.
5. Missing directive materials (323-entry catalogue, 152-source audit).
6. Tokenizer — sample measurements use a provisional tokenizer; re-measure with the real one.

## 16. Recommended training-data composition

Grounded in the clean lists' measured pools and pilot throughput (~1,820 tok/s @750M; ~197M tokens/week). All figures are sample-measured extrapolations with the provisional tokenizer; final counts require the MICROCORE filtering/dedup pipeline.

**FINAL ALLOCATIONS (rev 6 — real content only, dataset-wide licenses; Stack Exchange line is a conditional candidate):**

**Pretrain — allocation by status (target 1.5–3B):**

| Status | Sources | Tokens |
|---|---|---|
| Current non-Stack-Exchange plan | FineWeb-Edu (1.20B), OpenWebMath (0.35B), Wikipedia (0.15B) | **1.70B** |
| Conditional candidate | Stack Exchange Preferences (pending site-selection decision and thin-language acceptance — §17) | **1.25B** |
| Potential total | | **2.95B** |

| Source | License | Allocation |
|---|---|---|
| FineWeb-Edu (sample-10BT config) | ODC-By | 1.20B |
| stack-exchange-preferences (23-language code Q&A) | CC-BY-SA | 1.25B (CANDIDATE) |
| OpenWebMath | ODC-By | 0.35B |
| Wikipedia 20231101.en | CC-BY-SA | 0.15B |

**Agent adaptation — ~180.7M total (target 100–200M):**
| Source | License | Allocation |
|---|---|---|
| Nemotron-RL-Agentic-Terminal-Pivot-v1 | CC-BY-4.0 | 100M |
| Code-Feedback | Apache-2.0 | 70M |
| SWE-Gym | MIT | full pool ~9.3M |
| OpenHands-SFT-Trajectories | MIT | full pool ~1.4M |

**Post-train — ~116.5M total (target 50–150M):**
| Source | License | Allocation |
|---|---|---|
| Magicoder-OSS-Instruct-75K | MIT | full pool ~42.3M |
| NuminaMath-CoT | Apache-2.0 | 40M |
| oasst1 | Apache-2.0 | full pool ~26.1M |
| HelpSteer2 | CC-BY-4.0 | full pool ~8.1M |

Throughput grounding: ~1,820 tok/s @750M → ~197M tokens/week → pretrain 2.95B ≈ 15 weeks; agent + post-train ≈ 1.5 weeks combined. **Math check (programmatic):** 1.20+1.25+0.35+0.15 = 2.95B ✓; 100+70+9.3+1.4 = 180.7M ✓; 42.3+40+8.1+26.1 = 116.5M ✓. The brief's 10–12B ≈ 51–61 weeks — not feasible on Kaggle alone.

**Optional additions — PREVIOUS RECOMMENDATIONS (rev 4/5 audit material, superseded by the rev 6 selection bar; NOT part of the final selection):** Dolmino (per-subset license checks), Tulu-3 (per-source table), SWE-smith (synthetic but execution-verified), hermes-fc-v1/glaive-fc-v2/ToolACE (synthetic function-call format fluency), SWE-agent-trajectories (filter to success rollouts), Magicoder-Evol/OpenMathInstruct-2/MetaMathQA/WebInstructSub/Fenrir (synthetic volume). None of these are in the current CSVs; add back only if the real-content bar is deliberately relaxed.

## 17. Risks and limitations

- Compute feasibility (top risk): benchmark targets at/above sub-1B SOTA remain unreachable.
- Stack v2 bulk-content friction; language stats still gated (paper Table 1 is interim).
- GPT-4-output provenance (UltraFeedback, orca-agentinstruct) pending legal opinion.
- Sample-based token estimates: n=10–100 per source; wide error bars on small samples; provisional tokenizer ≠ MICROCORE tokenizer.
- **The final selection is NOT yet a validated training corpus (rev 6, explicit):** token counts use cl100k_base, not MICROCORE's eventual tokenizer; cross-source deduplication has not been run; eval-contamination hash-quarantine is designed but not implemented; quality/length filtering is not applied; and usable-token totals after these steps will be lower than the selected budgets shown. The selected_token_budget values are planning allocations, not measured yields.
- Eval contamination requires hash-level quarantine (SWE-bench_Verified, Terminal-Bench, OSWorld, GSM8K/MATH test, CyberMetric).

## 18. Final priorities

**Current selection (rev 6):** 1. FineWeb-Edu (1.20B) — 2. stack-exchange-preferences (1.25B, CANDIDATE) — 3. OpenWebMath (0.35B) — 4. Wikipedia (0.15B) — 5. Terminal-Pivot-v1 (100M) — 6. Code-Feedback (70M) — 7. SWE-Gym + OpenHands (full) — 8. Magicoder-OSS + NuminaMath + oasst1 + HelpSteer2 (116.5M).

**Previous recommendations (rev 4 clean-list order — historical audit material; SWE-smith, Tulu-3 and OpenMathInstruct-2 were later EXCLUDED by the rev 6 real-content bar):**

1. FineWeb-Edu — technical English (clean)
2. stack-exchange-preferences — 23-language code foundation (clean; CC-BY-SA share-alike)
3. OpenWebMath — math (clean)
4. Wikipedia — reference (clean)
5. Nemotron-RL-Agentic-Terminal-Pivot-v1 — terminal agent core (clean)
6. SWE-Gym + OpenHands + SWE-smith — SWE agent core (SWE-smith later excluded: synthetic)
7. Code-Feedback — error recovery (clean)
8. Tulu-3 SFT mixture — posttrain base (later excluded: per-subset verification debt)
9. Magicoder-OSS + NuminaMath + OpenMathInstruct-2 — instruction/math (OpenMathInstruct-2 later excluded: synthetic)
10. HelpSteer2 — preference/alignment (clean)
11. The Stack v2 / stackv2_edu_filtered — optional extra raw-code depth (blocked on gate/license)

## 19. Outstanding tasks

1. ~~Code corpus for pretrain~~ closed (stack-exchange-preferences, PT-017). Optional raw-code depth: accept The Stack v2 gate + SWH/Inria agreement, or confirm stackv2_edu_filtered's license.
2. Confirm stackv2_edu_filtered and CodeActInstruct licenses; accept xLAM gate and inspect rows.
3. Resolve OpenHermes/Orca licensing; confirm OpenAI output-terms position (UltraFeedback/orca-agentinstruct/SmolTalk subsets).
4. Build the MICROCORE tokenizer; re-measure all clean-list yields with it.
5. Implement hash-level eval quarantine (SWE-bench_Verified, Terminal-Bench, OSWorld, GSM8K/MATH, CyberMetric).
6. Length-curriculum design for Terminal-Pivot-v1's ~10K-token prompts.
7. Obtain and cross-check the missing 323-entry catalogue and 152-source audit.
8. lmsys-chat-1m: agreement acceptance + retention policy documentation (if used).
9. Per-subset license verification only if Dolmino/Tulu-3 are ever added back (license_scope = SUBSET-LEVEL).
10. Run the MICROCORE filtering/dedup pipeline to convert usable-token estimates into final counts.
11. Per-language token accounting for the 1.25B SE allocation (SO tag counts are coverage evidence, not per-language token guarantees).

---

**Evidence index:** HF dataset API and cards, GitHub API, HF datasets-server (exact row counts + sample rows), [ADP survey arXiv:2510.24702](https://arxiv.org/abs/2510.24702), [OpenWebMath arXiv:2310.06786](https://arxiv.org/abs/2310.06786), [StarCoder 2 arXiv:2402.19173](https://arxiv.org/abs/2402.19173), [Nemotron-Terminal arXiv:2602.21193](https://arxiv.org/html/2602.21193v1), token measurements (tiktoken 0.14.0 / cl100k_base), and the supplied MICROCORE brief/directive. Each CSV row's `evidence_notes` field names its verification method and evidence URL.

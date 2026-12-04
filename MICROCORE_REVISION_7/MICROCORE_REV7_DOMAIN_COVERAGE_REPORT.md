# MICROCORE Revision 7 — Domain Coverage Report

**Audit Date:** 2026-11-17  
**Scope:** 13 specialist domains per Rev 7 specification §1.2  
**Method:** Mapping of selected source tokens to domains; coverage assessed by unique records, token allocation, and qualitative depth.

---

## Domain Coverage Matrix

| # | Domain | Target | Allocated | Available (eligible) | Coverage | Status | Primary Sources |
|---|---|---:|---:|---:|---:|---|---|
| 1 | Python & Programming | 2.5B | 42M | 42M | 1.7% | 🔴 WEAK | Magicoder-OSS (SFT only) |
| 2 | Operating Systems | 1.5B | 160M | 160M | 10.7% | 🟡 PARTIAL | Nemotron-Pivot (terminal I/O) |
| 3 | Terminal Commands | 1.0B | 160M | 160M | 16.0% | 🟡 PARTIAL | Nemotron-Pivot (strongest) |
| 4 | Computer Science | 1.5B | 0 | 0* | 0% | 🔴 MISSING | *FineWeb-Edu/OpenWebMath contain CS but unmeasured |
| 5 | Cybersecurity | 1.0B | 0 | 0 | 0% | 🔴 **MISSING — CRITICAL** | None |
| 6 | Software Engineering | 1.5B | 11M | 11M | 0.7% | 🔴 WEAK | SWE-Gym (env specs) + OpenHands (491 trajs) |
| 7 | Repository Maintenance | 1.0B | 11M | 11M | 1.1% | 🔴 WEAK | Same as SE |
| 8 | Scientific Research (Computing) | 0.8B | 350M | 15.0B | 43.8% | 🟡 PARTIAL | OpenWebMath (350M allocated from 15B) |
| 9 | Professional Work | 0.8B | 34M | 34M | 4.3% | 🔴 WEAK | HelpSteer2 + oasst1 |
| 10 | Long-Horizon Execution | 0.5B | 161M | 161M | 32.2% | 🟡 PARTIAL | Nemotron-Pivot (median 45 steps) + OpenHands |
| 11 | Recovery from Failure | 0.5B | 246M | 246M | 49.1% | 🟡 PARTIAL | Code-Feedback (error loops) + Nemotron-Pivot (fault injection) |
| 12 | Advanced Technical English | 0.8B | 1.35B | 1.35B | 169% | 🟢 STRONG | FineWeb-Edu (1.2B) + OpenWebMath (0.35B) |
| 13 | Computational Mathematics | 1.0B | 390M | 15.0B | 39.0% | 🟡 PARTIAL | OpenWebMath (350M) + NuminaMath-CoT (40M) |

**Total Target:** 15.0B | **Total Allocated:** 2.72B | **Overall Coverage:** 18.1%

*FineWeb-Edu and OpenWebMath contain computer science content but it is not isolated/measured as a separate domain stream.

---

## Detailed Domain Assessments

### 1. Python & Programming — WEAK
- **Only source:** Magicoder-OSS-Instruct-75K (SFT, 42M tokens, 75K rows)
- **Gap:** No base pretrain Python code corpus. 2.5B target vs 42M = 98.3% shortfall.
- **Missing:** Real Python source files, libraries, frameworks, idioms, patterns, ecosystem.
- **22-language requirement:** Only Python covered (via SFT); 21 languages at 0.

### 2. Operating Systems — PARTIAL
- **Primary source:** Nemotron-Pivot (terminal I/O in Linux containers, 160M tokens)
- **Coverage:** Real command execution, process management, filesystem ops, networking commands.
- **Missing:** OS architecture, kernel internals, memory management, scheduling theory, driver model, boot process, BSD/Linux source code, man pages, sysadmin guides.
- **No dedicated OS textbook/documentation source.**

### 3. Terminal Commands — PARTIAL (Strongest Domain)
- **Primary source:** Nemotron-Pivot (2,716 trajectories, 31K samples, 160M tokens)
- **Strengths:** Real command→output sequences, fault injection, recovery, multi-step (median 45 steps), 630 ATCB tasks.
- **Limitations:** Teacher model (GLM-5.1) not human; Terminus-2 JSON format needs conversion; avg 10K tokens/prompt needs length curriculum; derived from terminal-bench tasks (quarantine).
- **Missing:** Pure Bash scripting, POSIX compliance, coreutils mastery, shell internals, tmux/screen, SSH, git CLI, package managers, build systems.

### 4. Computer Science — MISSING
- **No dedicated CS source selected.**
- FineWeb-Edu (web crawl) and OpenWebMath (math pages) contain CS content incidentally but:
  - Not isolated as CS stream
  - No algorithms/data structures textbook coverage
  - No compiler/PL theory
  - No databases/networking/distributed systems curricula
  - No formal methods/software correctness
- **Gap: 1.5B tokens completely unaddressed.**

### 5. Cybersecurity — MISSING (CRITICAL)
- **Zero tokens. Zero sources.**
- Fenrir v2.1: synthetic (excluded by real-content bar)
- cybersec-master-dataset: gated (401), metadata-heavy
- No NVD/CVE documentation, no OWASP, no CWE/CAPEC, no Juliet, no secure coding examples, no patch analysis, no threat modeling, no incident response.
- **Gap: 1.0B tokens completely unaddressed.**

### 6. Software Engineering — WEAK
- **Sources:** SWE-Gym (2,438 env specs), OpenHands-SFT (491 success trajectories)
- **Tokens:** ~11M total
- **Coverage:** Real repo environments, test-driven fixes, GitHub-style issues
- **Missing:** Code review, refactoring, CI/CD, dependency management, API design, version migration, regression diagnosis, release engineering, static analysis, architecture decisions.

### 7. Repository Maintenance — WEAK
- **Same sources as SE.** No dedicated repo maintenance data.
- **Missing:** Monorepo management, dependency updates, security patching, license compliance, documentation sync, branch strategy, merge conflict resolution, semantic versioning, changelog generation.

### 8. Scientific Research (Computing) — PARTIAL
- **Primary:** OpenWebMath (350M allocated from 15B pool)
- **Coverage:** Mathematical foundations, numerical methods, optimization, scientific computing math
- **SFT supplement:** NuminaMath-CoT (40M, competition CoT)
- **Missing:** Computational physics, simulation, experimental methodology, reproducibility, measurement, modeling, research paper interpretation, reproducible scientific code.

### 9. Professional Work — WEAK
- **Sources:** HelpSteer2 (8.1M, preference), oasst1 (26.1M, chat)
- **Tokens:** 34M total
- **Coverage:** Human-annotated helpfulness, moderated technical chat
- **Missing:** Technical explanations, engineering reports, design documents, research summaries, documentation writing, code review language, incident reports, root-cause analysis, technical proposals, architecture decision records.

### 10. Long-Horizon Execution — PARTIAL
- **Primary:** Nemotron-Pivot (median 45 steps/trajectory, 2,716 trajectories)
- **Secondary:** OpenHands-SFT (3.3 turns avg, 491 trajectories)
- **Tokens:** 161M
- **Coverage:** Multi-step terminal tasks, planning, recovery, verification
- **Missing:** 100+ step trajectories, complex multi-repo tasks, weeks-long simulated projects, strategic replanning.

### 11. Recovery from Failure — PARTIAL (Second Strongest)
- **Primary:** Code-Feedback (66K conversations, 3.2 turns, execution-grounded error loops)
- **Secondary:** Nemotron-Pivot (fault-injection scenarios, recovery)
- **Tokens:** 246M
- **Strengths:** Real runtime errors → iterative fixes → verification; terminal command failures → recovery
- **Missing:** Compile-time error recovery, test failure diagnosis, flaky test handling, infrastructure failure recovery, data corruption recovery.

### 12. Advanced Technical English — STRONG (Over-allocated)
- **Primary:** FineWeb-Edu (1.2B allocated from 8.58B pool)
- **Secondary:** OpenWebMath (0.35B from 15B pool)
- **Tokens:** 1.35B allocated vs 0.8B target = 169%
- **Coverage:** Educational-filtered web text, technical documentation, math exposition
- **Note:** Strongest domain but tokens could be reallocated to weaker domains if deduplication allows.

### 13. Computational Mathematics — PARTIAL
- **Primary:** OpenWebMath (350M + 900M category allocation from 15B pool)
- **SFT:** NuminaMath-CoT (40M)
- **Tokens:** 390M allocated vs 1.0B target = 39%
- **Coverage:** Mathematical web pages, competition CoT, numerical methods
- **Missing:** Linear algebra, discrete math, calculus for computing, graph theory, number theory, logic, combinatorics, information theory, computational geometry, numerical stability, error analysis.

---

## Domain Coverage by Depth Level

| Domain | Foundational | Intermediate | Advanced | Practical | Exercises | Verifiable |
|---|---|---|---|---|---|---|
| Python & Programming | ❌ | ❌ | ❌ | 🟡 (SFT) | ❌ | ❌ |
| Operating Systems | 🟡 (terminal) | ❌ | ❌ | 🟡 (terminal) | ❌ | ❌ |
| Terminal Commands | 🟢 | 🟢 | 🟡 | 🟢 | 🟡 | 🟡 |
| Computer Science | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Cybersecurity | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Software Engineering | 🟡 (env specs) | 🟡 (trajectories) | ❌ | 🟡 | ❌ | ❌ |
| Repository Maintenance | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Scientific Research | 🟡 (math) | 🟡 (math) | ❌ | 🟡 (CoT) | 🟡 (competition) | 🟡 |
| Professional Work | 🟡 (chat) | ❌ | ❌ | 🟡 (preference) | ❌ | ❌ |
| Long-Horizon | 🟡 | 🟡 | ❌ | 🟡 | ❌ | 🟡 |
| Recovery from Failure | 🟢 | 🟢 | 🟡 | 🟢 | 🟡 | 🟡 |
| Advanced Tech English | 🟢 | 🟡 | ❌ | 🟡 | ❌ | ❌ |
| Computational Math | 🟢 | 🟡 | 🟡 | 🟡 | 🟢 | 🟡 |

**Legend:** 🟢 Strong | 🟡 Partial | ❌ Missing

---

## Priority Gaps Requiring New Sources

| Priority | Domain | Tokens Needed | Candidate Sources |
|---|---|---:|---|
| 1 | Cybersecurity | 1.0B | NVD/CVE docs, OWASP, Juliet, CISA KEV, secure coding corpora |
| 2 | Computer Science | 1.5B | CS textbooks (permissive), Stanford/mit OCW, algorithms corpora |
| 3 | Python & Programming | 2.5B | The Stack v2, stackv2_edu_filtered, GitHub permissive crawl |
| 4 | Software Engineering | 1.5B | GitHub PR/review data, Git commit corpora, CI/CD logs |
| 5 | Repository Maintenance | 1.0B | Same as SE + dependency management data |
| 6 | Operating Systems | 1.3B | xv6, FreeBSD/Linux docs (permissive), OS textbooks, man pages |
| 7 | Professional Work | 0.76B | Technical docs, design docs, incident reports, RFCs |
| 8 | Long-Horizon Execution | 0.34B | TerminalHorizon, recursive task synthesis, verified agent traces |
| 9 | Scientific Research | 0.45B | arXiv CS papers (permissive subset), reproducible compendia |
| 10 | Computational Mathematics | 0.61B | Numerical recipes, algorithm textbooks, math libraries docs |

---

## Recommendations

1. **Immediate:** Accept The Stack v2 gate + SWH agreement → unlocks 8B code tokens across 22 languages
2. **Immediate:** Identify permissive cybersecurity sources (CISA KEV, OWASP, NVD docs are public domain/government works)
3. **Near-term:** Build permissive GitHub crawl pipeline with licence detection
4. **Near-term:** Curate permissive CS textbook/OCW corpus
5. **Design:** Stratified subsampling for FineWeb-Edu (reallocate 0.55B from Tech English to other domains)
6. **Design:** Implement cross-dedup to measure true unique tokens before final allocation

---

*End of Domain Coverage Report*
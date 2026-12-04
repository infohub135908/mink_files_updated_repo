# MICROCORE Revision 7 — 22 Language Coverage Report

**Audit Date:** 2026-11-17  
**Specification:** Rev 7 §1.1 — Exactly 22 languages (Scala explicitly excluded)  
**Target Allocation:** 7.60B language-specific code tokens (part of 8.0B multilingual code category)  
**Method:** Mapping of selected source tokens to languages; coverage from actual code tokens only (not prose about language).

---

## Language Coverage Summary

| # | Language | Target | Allocated | Available | Coverage | Status | Sources |
|---|---|---:|---:|---:|---:|---|---|
| 1 | Python | 1.00B | 42M | 42M | 4.2% | 🔴 WEAK | Magicoder-OSS (SFT) |
| 2 | JavaScript | 750M | 0 | 0 | 0% | 🔴 MISSING | — |
| 3 | TypeScript | 650M | 0 | 0 | 0% | 🔴 MISSING | — |
| 4 | C++ | 600M | 0 | 0 | 0% | 🔴 MISSING | — |
| 5 | Java | 500M | 0 | 0 | 0% | 🔴 MISSING | — |
| 6 | C | 450M | 0 | 0 | 0% | 🔴 MISSING | — |
| 7 | Go | 400M | 0 | 0 | 0% | 🔴 MISSING | — |
| 8 | Rust | 400M | 0 | 0 | 0% | 🔴 MISSING | — |
| 9 | C# | 400M | 0 | 0 | 0% | 🔴 MISSING | — |
| 10 | SQL | 350M | 0 | 0 | 0% | 🔴 MISSING | — |
| 11 | Bash | 300M | 160M | 160M | 53.3% | 🟡 PARTIAL | Nemotron-Pivot (terminal) |
| 12 | PHP | 250M | 0 | 0 | 0% | 🔴 MISSING | — |
| 13 | HTML | 250M | 0 | 0 | 0% | 🔴 MISSING | — |
| 14 | Kotlin | 180M | 0 | 0 | 0% | 🔴 MISSING | — |
| 15 | R | 180M | 0 | 0 | 0% | 🔴 MISSING | — |
| 16 | YAML | 170M | 0 | 0 | 0% | 🔴 MISSING | — |
| 17 | Ruby | 150M | 0 | 0 | 0% | 🔴 MISSING | — |
| 18 | CSS | 150M | 0 | 0 | 0% | 🔴 MISSING | — |
| 19 | Swift | 150M | 0 | 0 | 0% | 🔴 MISSING | — |
| 20 | Dart | 120M | 0 | 0 | 0% | 🔴 MISSING | — |
| 21 | Lua | 100M | 0 | 0 | 0% | 🔴 MISSING | — |
| 22 | MATLAB | 100M | 0 | 0 | 0% | 🔴 MISSING | — |
| **TOTAL** | | **7.60B** | **202M** | **202M** | **2.7%** | | |

---

## Critical Finding: 21 of 22 Languages at Zero

**Only Bash has any allocation (160M via Terminal-Pivot terminal command trajectories).**  
**Python has 42M but only via SFT (Magicoder-OSS), not base pretrain.**  
**20 languages have ZERO tokens in the entire compliant corpus.**

The Rev 6 Stack Exchange allocation (1.25B) claimed coverage across all 23 languages but:
1. Was rejected on licence grounds (CC-BY-SA-4.0 share-alike)
2. Had unreliable classifier precision (C++: 0.089, Go: 0.133, Lua: 0.185)
3. 44% of tokens were non-SO prose
4. 8 languages <4M tokens even in SO-only scenario

---

## Per-Language Detail

### Python (Target: 1.00B) — WEAK
- **Allocated:** 42.3M (Magicoder-OSS SFT, 75K rows)
- **Type:** Instruction/response pairs grounded in real OSS code
- **Missing:** Base pretrain Python source files (stdlib, major libraries, frameworks, applications, scripts, notebooks)
- **Gap:** 957.7M tokens
- **Candidate fix:** The Stack v2 Python (233 GB / 56.9M files per StarCoder 2 Table 1)

### JavaScript (Target: 750M) — MISSING
- **Allocated:** 0
- **Gap:** 750M tokens
- **Candidate fix:** The Stack v2 JavaScript (1,115 GB / 108.9M files)

### TypeScript (Target: 650M) — MISSING
- **Allocated:** 0
- **Gap:** 650M tokens
- **Candidate fix:** The Stack v2 TypeScript (61 GB / 23.9M files)

### C++ (Target: 600M) — MISSING
- **Allocated:** 0
- **Gap:** 600M tokens
- **Candidate fix:** The Stack v2 C++ (354 GB / 43.2M files)

### Java (Target: 500M) — MISSING
- **Allocated:** 0
- **Gap:** 500M tokens
- **Candidate fix:** The Stack v2 Java (548 GB / 154.3M files)

### C (Target: 450M) — MISSING
- **Allocated:** 0
- **Gap:** 450M tokens
- **Candidate fix:** The Stack v2 C (202 GB / 20.8M files)

### Go (Target: 400M) — MISSING
- **Allocated:** 0
- **Gap:** 400M tokens
- **Candidate fix:** The Stack v2 Go (55 GB / 9.3M files)

### Rust (Target: 400M) — MISSING
- **Allocated:** 0
- **Gap:** 400M tokens
- **Candidate fix:** The Stack v2 Rust (16 GB / 2.2M files)

### C# (Target: 400M) — MISSING
- **Allocated:** 0
- **Gap:** 400M tokens
- **Candidate fix:** The Stack v2 C# (240 GB / 51.2M files)

### SQL (Target: 350M) — MISSING
- **Allocated:** 0
- **Gap:** 350M tokens
- **Candidate fix:** The Stack v2 SQL (282 GB / 5.3M files)

### Bash (Target: 300M) — PARTIAL
- **Allocated:** 160M (Nemotron-Pivot terminal command trajectories)
- **Type:** Real Bash commands in Linux container execution traces
- **Not:** Pure Bash source files (.sh scripts, shell functions, completions)
- **Gap:** 140M tokens
- **Candidate fix:** The Stack v2 Shell (20 GB / 10.7M files) + GitHub Bash scripts

### PHP (Target: 250M) — MISSING
- **Allocated:** 0
- **Gap:** 250M tokens
- **Candidate fix:** The Stack v2 PHP (225 GB / 46.0M files)

### HTML (Target: 250M) — MISSING
- **Allocated:** 0
- **Gap:** 250M tokens
- **Candidate fix:** The Stack v2 HTML (2,420 GB / 90.2M files) — largest by volume

### Kotlin (Target: 180M) — MISSING
- **Allocated:** 0
- **Gap:** 180M tokens
- **Candidate fix:** The Stack v2 (Kotlin in 658-lang list; in smol-17 subset)

### R (Target: 180M) — MISSING
- **Allocated:** 0
- **Gap:** 180M tokens
- **Candidate fix:** The Stack v2 R (22 GB / 5.2M files)

### YAML (Target: 170M) — MISSING
- **Allocated:** 0
- **Gap:** 170M tokens
- **Candidate fix:** The Stack v2 YAML (~8 GB subsample per Appendix C.2)

### Ruby (Target: 150M) — MISSING
- **Allocated:** 0
- **Gap:** 150M tokens
- **Candidate fix:** The Stack v2 Ruby (32 GB / 17.8M files)

### CSS (Target: 150M) — MISSING
- **Allocated:** 0
- **Gap:** 150M tokens
- **Candidate fix:** The Stack v2 CSS (162 GB / 23.9M files)

### Swift (Target: 150M) — MISSING
- **Allocated:** 0
- **Gap:** 150M tokens
- **Candidate fix:** The Stack v2 Swift (24 GB / 7.2M files)

### Dart (Target: 120M) — MISSING
- **Allocated:** 0
- **Gap:** 120M tokens
- **Candidate fix:** The Stack v2 (Dart in 658-lang list)

### Lua (Target: 100M) — MISSING
- **Allocated:** 0
- **Gap:** 100M tokens
- **Candidate fix:** The Stack v2 Lua (34 GB / 2.4M files)

### MATLAB (Target: 100M) — MISSING
- **Allocated:** 0
- **Gap:** 100M tokens
- **Candidate fix:** The Stack v2 (MATLAB in 658-lang list); MATLAB File Exchange (licence check needed)

---

## Scala — EXPLICITLY EXCLUDED

Per Rev 7 specification §1.1: "Do not add Scala."

Rev 6 included Scala (112,783 SO questions, 1.5M token estimate in Stack Exchange audit). All Scala entries have been removed from Rev 7 manifests.

---

## StarCoder 2 / The Stack v2 Reference (Paper Table 1)

| Language | Size (GB) | Files (M) | Status |
|---|---:|---:|---|
| Python | 233.3 | 56.9 | GATED |
| JavaScript | 1,115.4 | 108.9 | GATED |
| TypeScript | 61.0 | 23.9 | GATED |
| C++ | 353.9 | 43.2 | GATED |
| Java | 548.0 | 154.3 | GATED |
| C | 202.1 | 20.8 | GATED |
| C# | 239.9 | 51.2 | GATED |
| PHP | 224.6 | 46.0 | GATED |
| HTML | 2,419.9 | 90.2 | GATED |
| CSS | 161.7 | 23.9 | GATED |
| SQL | 281.5 | 5.3 | GATED |
| Shell (Bash) | 19.8 | 10.7 | GATED |
| Ruby | 31.7 | 17.8 | GATED |
| Go | 54.6 | 9.3 | GATED |
| Rust | 15.6 | 2.2 | GATED |
| Swift | 23.8 | 7.2 | GATED |
| Scala | 12.7 | 4.5 | EXCLUDED |
| Lua | 33.9 | 2.4 | GATED |
| R | 22.4 | 5.2 | GATED |
| Kotlin | (in smol-17) | — | GATED |
| Dart | (in 658-list) | — | GATED |
| MATLAB | (in 658-list) | — | GATED |
| YAML | ~8 (subsample) | — | GATED |

**Total Stack v2 (dedup config):** ~900B tokens (StarCoder 2 paper) across 658 languages.

**This is the only known source that covers all 22 MICROCORE languages at scale.**  
**It is currently GATED.** Clearing the gate is the single highest-impact action for Rev 7.

---

## Alternative Sources for Individual Languages

| Language | Alternative Candidates | Licence Status |
|---|---|---|
| Python | GitHub permissive crawl, CodeParrot, CodeSearchNet (6 langs) | Varies |
| JavaScript/TypeScript | GitHub permissive crawl, npm packages (MIT/BSD) | Varies |
| C/C++ | GitHub permissive crawl, Linux kernel (GPL — excluded), LLVM (Apache-2.0) | Mixed |
| Java | GitHub permissive crawl, OpenJDK (GPL — excluded) | Mixed |
| Go | GitHub permissive crawl, Go stdlib (BSD-3) | Permissive |
| Rust | GitHub permissive crawl, Rust stdlib (MIT/Apache-2.0) | Permissive |
| C# | GitHub permissive crawl, .NET runtime (MIT) | Permissive |
| SQL | Public query corpora (Spider, WikiSQL — check licences) | Varies |
| PHP | GitHub permissive crawl | Varies |
| HTML/CSS | GitHub permissive crawl, W3C docs (check licence) | Mixed |
| Bash | GitHub permissive crawl, Ubuntu/Debian scripts (GPL — check) | Mixed |
| R | CRAN packages (GPL — mostly excluded), GitHub permissive | Mixed |
| YAML | GitHub permissive crawl (config files) | Varies |
| Ruby | GitHub permissive crawl, Ruby stdlib (BSD-2) | Permissive |
| Swift | GitHub permissive crawl, Swift stdlib (Apache-2.0) | Permissive |
| Dart | GitHub permissive crawl, Dart SDK (BSD-3) | Permissive |
| Lua | GitHub permissive crawl, Lua src (MIT) | Permissive |
| MATLAB | MATLAB File Exchange (check licence), Octave (GPL) | Unknown |

**Pattern:** For most languages, the only scalable permissive source is a **filtered GitHub crawl** or **The Stack v2**. Language-specific stdlibs are too small (<100M tokens each).

---

## Recommendations

1. **CRITICAL:** Clear The Stack v2 gate (auto-accept + SWH agreement) → unlocks 8B+ tokens across all 22 languages
2. **HIGH:** Confirm stackv2_edu_filtered license tag → 2.5B educational code tokens
3. **HIGH:** Build permissive-only GitHub crawl pipeline with licence detection (MIT/Apache-2.0/BSD/ISC)
4. **MEDIUM:** Curate language-specific stdlib/documentation corpora where licences permit (Go, Rust, C#, Swift, Dart, Lua, Ruby)
5. **DESIGN:** Stratified per-language allocation from FineWeb-Edu/OpenWebMath for code-adjacent prose (not a substitute for real code)

---

## Validation Requirements

Before any language allocation is finalized:
- [ ] MICROCORE tokenizer built and benchmarked per language
- [ ] Cross-source deduplication run (The Stack v2 ∩ GitHub crawl ∩ Magicoder-OSS)
- [ ] Syntax validation pass rate measured per language (tree-sitter / language parsers)
- [ ] Per-language token counts logged from filtering pipeline
- [ ] Scala fully purged from all manifests and accounting

---

*End of 22 Language Coverage Report*
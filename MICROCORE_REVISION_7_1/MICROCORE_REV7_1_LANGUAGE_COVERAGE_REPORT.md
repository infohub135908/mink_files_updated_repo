# MICROCORE Revision 7.1 — 22 Language Coverage Report

**Audit Date:** 2026-11-17  
**Specification:** Rev 7 §1.1 — Exactly 22 languages (Scala explicitly excluded)  
**Target Allocation:** 7.60B language-specific code tokens

---

## Language Coverage Summary

| # | Language | Target | Allocated | Coverage | Status | Sources |
|---|---|---:|---:|---:|---|---|
| 1 | Python | 1.00B | 42M | 4.2% | 🔴 WEAK | Magicoder-OSS (SFT) |
| 2 | JavaScript | 750M | 0 | 0% | 🔴 MISSING | — |
| 3 | TypeScript | 650M | 0 | 0% | 🔴 MISSING | — |
| 4 | C++ | 600M | 0 | 0% | 🔴 MISSING | — |
| 5 | Java | 500M | 0 | 0% | 🔴 MISSING | — |
| 6 | C | 450M | 0 | 0% | 🔴 MISSING | — |
| 7 | Go | 400M | 0 | 0% | 🔴 MISSING | — |
| 8 | Rust | 400M | 0 | 0% | 🔴 MISSING | — |
| 9 | C# | 400M | 0 | 0% | 🔴 MISSING | — |
| 10 | SQL | 350M | 0 | 0% | 🔴 MISSING | — |
| 11 | Bash | 300M | 160M | 53.3% | 🟡 PARTIAL | Nemotron-Pivot |
| 12 | PHP | 250M | 0 | 0% | 🔴 MISSING | — |
| 13 | HTML | 250M | 0 | 0% | 🔴 MISSING | — |
| 14 | Kotlin | 180M | 0 | 0% | 🔴 MISSING | — |
| 15 | R | 180M | 0 | 0% | 🔴 MISSING | — |
| 16 | YAML | 170M | 0 | 0% | 🔴 MISSING | — |
| 17 | Ruby | 150M | 0 | 0% | 🔴 MISSING | — |
| 18 | CSS | 150M | 0 | 0% | 🔴 MISSING | — |
| 19 | Swift | 150M | 0 | 0% | 🔴 MISSING | — |
| 20 | Dart | 120M | 0 | 0% | 🔴 MISSING | — |
| 21 | Lua | 100M | 0 | 0% | 🔴 MISSING | — |
| 22 | MATLAB | 100M | 0 | 0% | 🔴 MISSING | — |
| **TOTAL** | | **7.60B** | **202M** | **2.7%** | | |

---

## Key Improvements Over Rev 7

1. **CSS included in Magicoder language list** (was missing in Rev 7 — 21/22, now 22/22)
2. **Scala purged** from all manifests (Rev 7 included Scala in Stack Exchange estimates)
3. **Language coverage CSV fixed**: TOTAL row now has 15 columns (was 14), shortfall = target - allocated
4. **Language tags as JSON arrays** in selected CSVs (was unquoted comma-separated)

---

## Critical Finding: 20 of 22 Languages at Zero

Only Python (42M via Magicoder-OSS SFT) and Bash (160M via Nemotron-Pivot terminal trajectories) have any allocation. 20 languages have zero code tokens.

The path to 7.6B language-specific code tokens requires:
1. Clearing The Stack v2 gate (8B+ tokens across all 22 languages)
2. Building permissive GitHub crawl pipeline
3. Language-specific stdlib/documentation corpora

---

## StarCoder 2 / The Stack v2 Reference (Gated)

| Language | Size (GB) | Files (M) | Status |
|---|---:|---:|---|
| Python | 233.3 | 56.9 | GATED |
| JavaScript | 1,115.4 | 108.9 | GATED |
| HTML | 2,419.9 | 90.2 | GATED |
| Java | 548.0 | 154.3 | GATED |
| C++ | 353.9 | 43.2 | GATED |
| C# | 239.9 | 51.2 | GATED |
| PHP | 224.6 | 46.0 | GATED |
| CSS | 161.7 | 23.9 | GATED |
| SQL | 281.5 | 5.3 | GATED |
| TypeScript | 61.0 | 23.9 | GATED |
| Shell (Bash) | 19.8 | 10.7 | GATED |
| C | 202.1 | 20.8 | GATED |
| Ruby | 31.7 | 17.8 | GATED |
| Go | 54.6 | 9.3 | GATED |
| Rust | 15.6 | 2.2 | GATED |
| Swift | 23.8 | 7.2 | GATED |
| Lua | 33.9 | 2.4 | GATED |
| R | 22.4 | 5.2 | GATED |
| Kotlin | (smol-17) | — | GATED |
| Dart | (658-list) | — | GATED |
| MATLAB | (658-list) | — | GATED |
| YAML | ~8 (subsample) | — | GATED |

**Scala: EXCLUDED (12.7 GB / 4.5M files) — per Rev 7 §1.1**

---

*End of Language Coverage Report*
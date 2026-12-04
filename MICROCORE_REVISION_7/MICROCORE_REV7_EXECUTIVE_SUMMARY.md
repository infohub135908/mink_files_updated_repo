# MICROCORE Revision 7 — Executive Summary

**Audit Date:** 2026-11-17  
**Model Target:** 750M parameters, 15B base-pretraining tokens (20:1 ratio)  
**Auditor:** Kilo (independent forensic review)

---

## One-Page Summary

| Metric | Rev 6 Claim | Rev 7 Verified | Status |
|---|---:|---:|---|
| **Base Pretrain Tokens** | 2.95B | **1.55B** | ❌ 90% shortfall |
| **Agent Adaptation Tokens** | 180.7M | **180.7M** | ⚠️ 64% shortfall vs 500M target |
| **SFT Tokens** | 108.5M | **108.5M** | ⚠️ 64% shortfall vs 300M target |
| **Preference Tokens** | 8.1M | **8.1M** | ❌ 92% shortfall vs 100M target |
| **22-Language Code Coverage** | 1.25B (claimed) | **202M** | ❌ 2.7% of 7.6B target |
| **Cybersecurity Coverage** | 0 | **0** | ❌ 100% gap |
| **Sources Passing Hard Gates** | 12 | **10** | 2 excluded (share-alike) |
| **Cross-Deduplication** | Not run | Not run | 🔴 Blocking |
| **MICROCORE Tokenizer** | Not built | Not built | 🔴 Blocking |

---

## Critical Findings

### 1. Licence Violations Invalidate 47.5% of Pretrain Budget
- **Wikipedia (CC-BY-SA-3.0)** — 0.15B tokens excluded
- **Stack Exchange (CC-BY-SA-4.0)** — 1.25B tokens excluded  
- §6.3 explicitly excludes share-alike without documented legal review → **no review exists**

### 2. No Multilingual Code Foundation Exists
- The Stack v2: **gated** (auto-accept + SWH agreement required)
- stackv2_edu_filtered: **license unclear** (no tag on card)
- GitHub permissive crawl: **not built**
- **Result:** 8B token target → 0 tokens secured

### 3. 21 of 22 Languages Have Zero Code Tokens
Only Bash has partial coverage (160M via Terminal-Pivot trajectories, not source files). Python has 42M via Magicoder-OSS SFT only.

### 4. Cybersecurity Domain Completely Absent
- Fenrir v2.1: synthetic (excluded by real-content bar)
- cybersec-master-dataset: gated (401), metadata-heavy
- No permissive cyber source identified

### 5. All Token Counts Provisional
- Tokenizer: tiktoken cl100k_base (GPT-3.5/4 BPE) — **not MICROCORE tokenizer**
- Cross-deduplication: **not performed**
- Subsampling methods: **undefined** for 70M/100M/40M allocations

---

## Compliant Core (10 Sources)

| Stage | Sources | Licences | Tokens |
|---|---|---|---|
| **Pretrain** | FineWeb-Edu, OpenWebMath | ODC-By, ODC-By | 1.55B |
| **Agent** | SWE-Gym, OpenHands-SFT, Code-Feedback, Nemotron-Pivot | MIT, MIT, Apache-2.0, CC-BY-4.0 | 180.7M |
| **SFT** | Magicoder-OSS, NuminaMath-CoT, oasst1 | MIT, Apache-2.0, Apache-2.0 | 108.5M |
| **Preference** | HelpSteer2 | CC-BY-4.0 | 8.1M |

---

## Immediate Priorities (Ranked)

1. **Build MICROCORE tokenizer** — all counts invalid without it
2. **Clear The Stack v2 gate** OR build permissive GitHub code crawl — only path to 8B code tokens
3. **Find permissive cybersecurity source** — NVD/CVE docs, OWASP, Juliet test suites, CISA KEV
4. **Run cross-source deduplication** — MinHash + exact hash pipeline
5. **Design stratified subsampling** — for all "subsample" budget lines
5. **Remove Scala** from all language accounting (Rev 7 = 22 languages only)

---

## Honest Assessment

**The 15B base-pretraining target is not met. The verified compliant corpus provides 1.55B tokens (10.3% of target).**

This report documents the shortfall transparently rather than concealing it with ineligible sources. The 8 compliant pretrain sources (FineWeb-Edu, OpenWebMath) provide strong technical English and math foundations, but the **code, cybersecurity, OS, and SE domains are effectively empty**.

The path forward requires either:
- Accepting share-alike sources with documented legal review, OR
- Securing permissive alternatives for the 13.45B token gap

**No amount of re-analysis changes the licensing facts or the absence of a permissive multilingual code corpus.**

---

*End of Executive Summary*
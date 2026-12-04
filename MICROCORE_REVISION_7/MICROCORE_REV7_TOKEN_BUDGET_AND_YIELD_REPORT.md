# MICROCORE Revision 7 — Token Budget and Yield Report

**Audit Date:** 2026-11-17  
**Tokenizer:** tiktoken 0.14.0 / cl100k_base (PROVISIONAL — MICROCORE tokenizer not built)  
**Deduplication:** NOT RUN (all counts pre-dedup)  
**Accounting Standard:** §2.4 token classification hierarchy

---

## Token Classification Hierarchy (§2.4)

All token counts in this report are classified at the **measured_tokens** level (raw tokenizer-counted tokens from sample extrapolation). The following levels are NOT yet achieved:

| Level | Status | Notes |
|---|---|---|
| Raw estimated tokens | ✅ | Dataset card claims |
| Raw tokenizer-counted tokens | ✅ | Sample extrapolation (cl100k_base) |
| Structurally valid tokens | ❌ | No schema validation pipeline run |
| Licence-eligible tokens | ⚠️ | Applied at source level only |
| Quality-filtered tokens | ❌ | No quality filtering pipeline run |
| Language-validated tokens | ❌ | No language classification pipeline run |
| Deduplicated usable tokens | ❌ | Cross-source dedup NOT RUN |
| Allocated training tokens | ✅ | Planning allocations only |
| Actual processed training tokens | ❌ | Training not started |

**All "final_usable_tokens" in manifests = raw tokenizer-counted tokens (level 2).** True usable tokens will be lower after filtering and dedup.

---

## Base Pretrain Budget (Target: 15.0B)

| Category | Target | Allocated | Sources | Measured Pool | Fill % |
|---|---:|---:|---|---:|---:|
| Multilingual source code & repo context | 8.0B | **0** | NONE | 0 | 0% |
| CS, OS, Terminal foundations | 1.7B | 260M | Nemotron-Pivot (160M) + SWE-Gym/OpenHands (11M) | 171M | 15% |
| Defensive cybersecurity | 0.9B | **0** | NONE | 0 | 0% |
| Software engineering & repo maintenance | 1.4B | 11M | SWE-Gym + OpenHands | 11M | 0.8% |
| Computing-related scientific research | 0.6B | 350M | OpenWebMath | 15.0B | 58% |
| Computational mathematics | 0.9B | 1.25B | OpenWebMath (350M+900M) + NuminaMath (40M) | 15.0B | 139% |
| Advanced technical English & professional work | 0.7B | 1.35B | FineWeb-Edu (1.2B) + OpenWebMath (0.35M) | 23.6B | 193% |
| General technical foundations | 0.8B | 0.8B | FineWeb-Edu | 8.58B | 100% |
| **TOTAL** | **15.0B** | **4.02B** | | | **27%** |

**Note:** Allocations exceed measured pools in some categories due to double-counting (FineWeb-Edu and OpenWebMath tokens assigned to multiple categories). After cross-dedup and single-primary-category assignment, actual fill will be lower.

### Honest Fill Calculation (Single Primary Category Only)

| Source | Primary Category | Unique Tokens (est.) | Allocated |
|---|---|---:|---:|
| FineWeb-Edu | general_technical_foundations | 8.58B | 1.20B |
| OpenWebMath | computational_mathematics | 15.0B | 1.25B* |
| Nemotron-Pivot | terminal_commands | 160M | 100M |
| SWE-Gym + OpenHands | software_engineering | 11M | 11M |
| **Total Unique** | | **~23.7B** | **2.56B** |

*OpenWebMath allocated to computational_mathematics (350M + 900M) + scientific_research (600M) = 1.85B but pool is 15B; actual unique allocation limited by dedup.

**Realistic base pretrain fill: ~2.56B / 15.0B = 17.1%** (vs 27% naive sum)

---

## Language-Specific Code Budget (Target: 7.60B)

| Language | Target | Allocated | Source | Status |
|---|---:|---:|---|---|
| Python | 1.00B | 42M | Magicoder-OSS (SFT) | 4.2% |
| JavaScript | 750M | 0 | — | 0% |
| TypeScript | 650M | 0 | — | 0% |
| C++ | 600M | 0 | — | 0% |
| Java | 500M | 0 | — | 0% |
| C | 450M | 0 | — | 0% |
| Go | 400M | 0 | — | 0% |
| Rust | 400M | 0 | — | 0% |
| C# | 400M | 0 | — | 0% |
| SQL | 350M | 0 | — | 0% |
| Bash | 300M | 160M | Nemotron-Pivot | 53.3% |
| PHP | 250M | 0 | — | 0% |
| HTML | 250M | 0 | — | 0% |
| Kotlin | 180M | 0 | — | 0% |
| R | 180M | 0 | — | 0% |
| YAML | 170M | 0 | — | 0% |
| Ruby | 150M | 0 | — | 0% |
| CSS | 150M | 0 | — | 0% |
| Swift | 150M | 0 | — | 0% |
| Dart | 120M | 0 | — | 0% |
| Lua | 100M | 0 | — | 0% |
| MATLAB | 100M | 0 | — | 0% |
| **TOTAL** | **7.60B** | **202M** | | **2.7%** |

---

## Downstream Budgets

### Agent Adaptation (Target: 500M)

| Source | Pool | Allocated | Fill |
|---|---:|---:|---:|
| Nemotron-Pivot | 159.8M | 100M | 20.0% |
| Code-Feedback | 85.9M | 70M | 14.0% |
| SWE-Gym | 9.3M | 9.3M | 1.9% |
| OpenHands-SFT | 1.4M | 1.4M | 0.3% |
| **Total** | **256.4M** | **180.7M** | **36.1%** |

**Shortfall:** 319.3M (64%)

### SFT (Target: 300M)

| Source | Pool | Allocated | Fill |
|---|---:|---:|---:|
| Magicoder-OSS | 42.3M | 42.3M | 14.1% |
| NuminaMath-CoT | 844.6M | 40M | 13.3% |
| oasst1 | 26.1M | 26.1M | 8.7% |
| **Total** | **913M** | **108.5M** | **36.2%** |

**Shortfall:** 191.5M (64%)

### Preference (Target: 100M)

| Source | Pool | Allocated | Fill |
|---|---:|---:|---:|
| HelpSteer2 | 8.1M | 8.1M | 8.1% |
| **Total** | **8.1M** | **8.1M** | **8.1%** |

**Shortfall:** 91.9M (92%)

---

## Token Count Provenance

| Source | Method | Sample Size | Mean Tokens/Rec | Extrapolation | Cross-Validation |
|---|---|---:|---:|---:|---|
| FineWeb-Edu (sample-10BT) | datasets-server stream | 46 | 886.6 | 8.58B | ✅ 1.35T vs 1.3T documented |
| OpenWebMath | datasets-server stream | 15 | 2,381.9 | 15.0B | ✅ 15.0B vs 14.7B documented |
| SWE-Gym | datasets-server stream (full) | 11 | 3,826.2 | 9.3M | N/A |
| OpenHands-SFT | datasets-server stream | 10 | 2,885.3 | 1.4M | N/A |
| Code-Feedback | datasets-server stream | 32 | 1,293.8 | 85.9M | N/A |
| Nemotron-Pivot | datasets-server stream | 10 | 5,136.5 | 159.8M | N/A |
| Magicoder-OSS | datasets-server stream | 72 | 563.1 | 42.3M | N/A |
| NuminaMath-CoT | datasets-server stream | 64 | 982.5 | 844.6M | N/A |
| HelpSteer2 | datasets-server stream | 96 | 377.9 | 8.1M | N/A |
| oasst1 | datasets-server stream | 100 | 294.2 | 26.1M | N/A |

**All samples:** Uniform random from datasets-server; tokenizer: tiktoken cl100k_base; dates: 2026-11-15/16.

---

## Subsampling Methods (UNDEFINED — Blocking)

| Allocation | Pool | Fraction | Method Required |
|---|---:|---:|---:|
| FineWeb-Edu 1.20B | 8.58B | 14.0% | Stratified by URL domain / quality score / language |
| OpenWebMath 350M | 15.0B | 2.3% | Stratified by math domain / difficulty / source |
| OpenWebMath 900M | 15.0B | 6.0% | Stratified (separate from 350M) |
| OpenWebMath 600M | 15.0B | 4.0% | Stratified (separate from above) |
| Nemotron-Pivot 100M | 159.8M | 62.6% | Length-stratified (prompt token buckets) + task diversity |
| Code-Feedback 70M | 85.9M | 81.5% | Conversation-length stratified + error-type diversity |
| NuminaMath 40M | 844.6M | 4.7% | Competition/grade stratified + GSM8K/MATH test quarantine |

**No subsampling implemented.** All allocations are planning figures only.

---

## Deduplication Impact Estimates (Projected)

| Dedup Level | Expected Reduction | Affected Sources |
|---|---:|---|
| Exact hash (intra-source) | 1-5% | All (sources report some dedup) |
| Exact hash (cross-source) | 5-15% | FineWeb-Edu ∩ OpenWebMath; SWE-Gym ∩ OpenHands; Code-Feedback ∩ Magicoder |
| Near-dedup (MinHash, Jaccard 0.9) | 10-25% | FineWeb-Edu (web crawl), OpenWebMath (math pages) |
| **Total projected unique reduction** | **15-35%** | |

**After 25% dedup estimate:** 2.56B → ~1.92B unique base pretrain tokens (12.8% of 15B target)

---

## Tokenizer Dependency

**BLOCKING:** No MICROCORE tokenizer exists.

| Risk | Impact |
|---|---|
| cl100k_base ≠ MICROCORE tokenizer | All token counts invalid for final training |
| cl100k_base optimized for English | Code tokenization efficiency unknown; may over/under-count by 20-40% per language |
| No vocabulary coverage analysis | Unknown OOV rate for 22 languages + technical domains |
| No compression ratio measurement | Cannot convert byte counts → token counts accurately |

**Required before final budget lock:**
1. Train MICROCORE tokenizer on representative 22-language + domain sample (min 1B tokens)
2. Re-tokenize all selected source samples
3. Measure compression ratio vs cl100k_base per language/domain
4. Recalculate all budgets with MICROCORE tokenizer
5. Document vocabulary coverage per language

---

## Summary: Honest Budget Position

| Stage | Target | Planned (naive) | Planned (dedup-adjusted) | Shortfall |
|---|---:|---:|---:|---:|
| Base Pretrain | 15.0B | 4.02B | ~1.9B | **13.1B (87%)** |
| Agent Adaptation | 500M | 180.7M | ~135M | **365M (73%)** |
| SFT | 300M | 108.5M | ~81M | **219M (73%)** |
| Preference | 100M | 8.1M | ~6M | **94M (94%)** |
| **TOTAL** | **15.9B** | **4.32B** | **~2.1B** | **13.8B (87%)** |

**The 15B base-pretraining target is not met. The honest compliant corpus provides ~1.9B unique tokens (12.7% of target) after projected deduplication.**

---

*End of Token Budget and Yield Report*
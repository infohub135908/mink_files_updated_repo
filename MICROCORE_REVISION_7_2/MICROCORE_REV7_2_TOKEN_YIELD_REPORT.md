# MICROCORE Revision 7.1 — Token Yield Report

**Audit Date:** 2026-11-17  
**Tokenizer:** tiktoken 0.14.0 / cl100k_base (PROVISIONAL — MICROCORE tokenizer not built)  
**Deduplication:** NOT RUN (all counts pre-dedup)  
**Accounting Standard:** §2.4 token classification hierarchy

---

## Token Classification Hierarchy

All token counts are at **raw tokenizer-counted** level (level 2). The following levels are NOT yet achieved:

| Level | Status |
|---|---|
| Raw estimated tokens | ✅ |
| Raw tokenizer-counted tokens | ✅ (provisional tokenizer) |
| Structurally valid tokens | ❌ |
| Licence-eligible tokens | ⚠️ (source-level only) |
| Quality-filtered tokens | ❌ |
| Language-validated tokens | ❌ |
| Deduplicated usable tokens | ❌ |
| Allocated training tokens | ✅ (planning only) |
| Actual processed training tokens | ❌ |

---

## Base Pretrain Yield

| Source | Pool (cl100k) | Licence-Eligible | Quality-Filtered | Unique (est.) | Allocated |
|---|---:|---:|---:|---:|---:|
| FineWeb-Edu | 8.58B | 8.58B | 8.58B | 8.58B | 1.2B (web) + 0.8B (gen) + 0.7B (tech eng) |
| OpenWebMath | 15.0B | 15.0B | 15.0B | 15.0B | 1.85B (math + sci) |
| Nemotron-Pivot | 159.8M | 159.8M | 159.8M | 159.8M | 100M (os/terminal) |
| SWE-Gym + OpenHands | 10.7M | 10.7M | 10.7M | 10.7M | 10.7M (SE) |
| **Total Unique** | | | | **~23.7B** | **~4.02B planned** |

**Note:** FineWeb-Edu and OpenWebMath tokens are assigned to multiple categories (planned allocation exceeds unique pool). After single-primary-category assignment: ~2.56B unique base pretrain tokens = 17% of 15B target.

---

## Downstream Yield

| Stage | Target | Sources | Pool | Allocated | Fill % |
|---|---:|---|---:|---:|---:|
| Agent Adaptation | 500M | Nemotron-Pivot, Code-Feedback, SWE-Gym, OpenHands-SFT | 256.4M | 180.7M | 36% |
| SFT | 300M | Magicoder-OSS, NuminaMath-CoT (oasst1 reserve) | 886.9M | 82.3M | 27% |
| Preference | 100M | HelpSteer2 | 8.1M | 8.1M | 8% |

---

## Subsampling Methods (UNDEFINED — Blocking)

| Allocation | Pool | Fraction | Method Required |
|---|---:|---:|---|
| FineWeb-Edu 1.2B | 8.58B | 14.0% | Stratified by URL domain / quality score |
| OpenWebMath 1.85B | 15.0B | 12.3% | Stratified by math domain / difficulty |
| Nemotron-Pivot 100M | 159.8M | 62.6% | Length-stratified (prompt token buckets) |
| Code-Feedback 70M | 85.9M | 81.5% | Conversation-length stratified |
| NuminaMath 40M | 844.6M | 4.7% | Competition/grade stratified + test quarantine |

---

## Deduplication Impact (Projected, Not Measured)

| Level | Expected Reduction | Status |
|---|---:|---|
| Exact hash (intra-source) | 1-5% | Not run |
| Exact hash (cross-source) | 5-15% | Not run |
| Near-dedup (MinHash) | 10-25% | Not run |
| **Total projected** | **15-35%** | Not measured |

**After 25% dedup estimate:** 2.56B → ~1.92B unique base pretrain tokens (12.8% of 15B target)

---

## Tokenizer Dependency

**BLOCKING:** No MICROCORE tokenizer exists. All counts use provisional tiktoken cl100k_base.

Required before final budget lock:
1. Train MICROCORE tokenizer on representative 22-language + domain sample
2. Re-tokenize all selected source samples
3. Measure compression ratio per language/domain
4. Recalculate all budgets with MICROCORE tokenizer

---

*End of Token Yield Report*
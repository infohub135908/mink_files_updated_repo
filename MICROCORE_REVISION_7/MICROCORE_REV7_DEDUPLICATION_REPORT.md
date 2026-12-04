# MICROCORE Revision 7 — Deduplication Report

**Audit Date:** 2026-11-17  
**Standard:** §8 Deduplication and Dataset Overlap  
**Status:** CROSS-SOURCE DEDUPLICATION NOT YET RUN  
**All figures below are PRE-DEDUP estimates.**

---

## Deduplication Strategy (§8)

| Level | Method | Threshold | Tools |
|---|---|---|---|
| Exact raw-record hash | SHA256(full_record) | Exact match | xxhash / hashlib |
| Normalized text hash | SHA256(normalized_text) | Exact match | whitespace/case normalization |
| Code file hash | SHA256(source_code) | Exact match | tree-sitter AST normalization |
| Near-duplicate (prose) | MinHash LSH | Jaccard ≥ 0.9 | datasketch / custom |
| Near-duplicate (code) | AST fingerprint + MinHash | Jaccard ≥ 0.85 | tree-sitter + datasketch |
| Repository/fork overlap | Git remote URL + commit history | Same repo | GitHub API / git |
| Repeated documentation | Normalized text hash | Exact match | SHA256 |
| Duplicate answers/conversations | Normalized text hash | Jaccard ≥ 0.95 | SHA256 + MinHash |
| Benchmark contamination | Hash-level quarantine | Exact match | SHA256(test_cases) |

---

## Intra-Source Deduplication (Source-Reported)

| Source | Source-Reported Dedup | Method | MICROCORE Verification |
|---|---|---|---|
| FineWeb-Edu | Pipeline dedup (URL + content) | MinHash + exact | Not verified |
| OpenWebMath | String-based dedup (per paper) | Exact string | Cross-validated token count consistent |
| SWE-Gym | Instance-level (unique repos) | Repo URL | 11 unique repos confirmed |
| OpenHands-SFT | Trajectory-level (success split) | Task ID | 491 unique trajectories |
| Code-Feedback | Conversation-level | Not documented | Not verified |
| Nemotron-Pivot | Max 5 trajectories/task | Task ID | 630 tasks, 2,716 trajectories |
| Magicoder-OSS | Seed dedup | Not documented | Not verified |
| NuminaMath-CoT | Source dedup documented | Not documented | Not verified |
| HelpSteer2 | Not documented | None | Not verified |
| oasst1 | Tree-level dedup | Conversation tree | Not verified |

---

## Cross-Source Overlap Analysis (Projected)

### High-Confidence Overlaps (Known)

| Source A | Source B | Overlap Type | Estimated Overlap | Action |
|---|---|---|---|---|
| OpenWebMath | Proof-Pile-2 | Subset (OpenWebMath ⊂ Proof-Pile-2) | 100% of OpenWebMath | QUARANTINE: Do not add Proof-Pile-2 |
| SWE-Gym | OpenHands-SFT | Derived (OpenHands runs on SWE-Gym envs) | 100% of OpenHands envs | QUARANTINE: Hash-level vs SWE-bench |
| Nemotron-Pivot | Terminal-Bench | Derived (ATCB tasks from Terminal-Bench) | Partial (630 tasks) | QUARANTINE: Hash-level vs Terminal-Bench |
| SWE-Gym | SWE-bench_Verified | Same repos/tasks | 500 instances | QUARANTINE: Hash-level vs eval |
| Code-Feedback | Magicoder-OSS | Both from public GitHub Python | Unknown | MONITOR: Hash-level dedup |
| FineWeb-Edu | oasst1 | Common Crawl may contain chat pages | Unknown | MONITOR: MinHash sample |
| FineWeb-Edu | Code-Feedback | Web crawl may contain code docs | Unknown | MONITOR: MinHash sample |

### Potential Overlaps (Require Measurement)

| Source A | Source B | Overlap Likelihood | Measurement Needed |
|---|---|---|---|
| FineWeb-Edu | OpenWebMath | Medium (both from Common Crawl) | MinHash sample 100K each |
| FineWeb-Edu | NuminaMath-CoT | Low (math competition vs web) | MinHash sample |
| OpenWebMath | NuminaMath-CoT | High (GSM8K/MATH lineage) | Exact hash on problem text |
| Magicoder-OSS | The Stack v2 (if added) | High (both from GitHub) | Exact hash on code files |
| Nemotron-Pivot | Code-Feedback | Low (terminal vs Python exec) | MinHash sample |

---

## Deduplication Pipeline Design (Not Yet Implemented)

### Phase 1: Exact Hash (Intra + Cross)
```python
# Pseudocode
for source in selected_sources:
    for record in source:
        hash = sha256(normalize(record.content))
        if hash in global_hash_set:
            mark_duplicate(record, hash)
        else:
            global_hash_set.add(hash)
```

### Phase 2: MinHash LSH (Prose)
- Target: FineWeb-Edu, OpenWebMath, oasst1, HelpSteer2
- Shingles: 5-gram character / 13-gram word
- Bands: 20, Rows: 5 → Jaccard ~0.9
- LSH buckets → candidate pairs → Jaccard verification

### Phase 3: AST Fingerprint (Code)
- Target: Code-Feedback, Magicoder-OSS, Nemotron-Pivot (code blocks), SWE-Gym/OpenHands (code actions)
- Parser: tree-sitter (per language)
- Fingerprint: Normalized AST structure + identifier abstraction
- Similarity: Jaccard on fingerprint sets

### Phase 4: Benchmark Quarantine
- Load all eval sets: SWE-bench_Verified, Terminal-Bench, OSWorld, GSM8K/MATH test, CyberMetric
- Compute SHA256 of problem statements / test cases / prompts
- Filter any training record with matching hash
- Log quarantine count per source

---

## Projected Dedup Impact

| Stage | Pre-Dedup Tokens | Projected Unique (25% reduction) | Notes |
|---|---:|---:|---|
| Base Pretrain | 4.02B (naive sum) / 2.56B (unique primary) | ~1.9B | FineWeb-Edu/OpenWebMath overlap ~10-15%; web crawl near-dup ~20% |
| Agent Adaptation | 180.7M | ~135M | SWE-Gym ∩ OpenHands env overlap; Code-Feedback ∩ Pivot minimal |
| SFT | 108.5M | ~81M | Magicoder ∩ NuminaMath minimal; oasst1 distinct |
| Preference | 8.1M | ~6M | HelpSteer2 distinct |

**Overall: ~2.1B unique tokens projected vs 15.9B target = 13.2% fill rate.**

---

## Deduplication Validation Requirements

Before training:
- [ ] Exact hash dedup implemented and run on all selected sources
- [ ] MinHash LSH implemented for prose sources (FineWeb-Edu, OpenWebMath, oasst1, HelpSteer2)
- [ ] AST fingerprint implemented for code sources (Code-Feedback, Magicoder-OSS, Nemotron-Pivot code blocks, SWE-Gym/OpenHands)
- [ ] Benchmark quarantine implemented for all 5 eval sets
- [ ] Dedup logs produced: duplicate counts, hash collisions, removal decisions
- [ ] Final unique token counts computed with MICROCORE tokenizer
- [ ] Per-language dedup impact measured (code sources)
- [ ] Per-domain dedup impact measured

---

## Current Deduplication Stats (Sample-Level Only)

| Analysis | Scope | Records Compared | Exact Dups | Near Dups (J≥0.9) | Status |
|---|---|---|---|---|---|
| DD-001 | FineWeb-Edu intra | 92 | 0 | 0 | Sample only |
| DD-002 | OpenWebMath intra | 30 | 0 | 0 | Sample only |
| DD-003 | Code-Feedback intra | 32 | 0 | 0 | Sample only |
| DD-004 | Nemotron-Pivot intra | 10 | 0 | 0 | Sample only |
| DD-005 | Magicoder-OSS intra | 72 | 0 | 0 | Sample only |
| DD-006 | NuminaMath-CoT intra | 64 | 0 | 0 | Sample only |
| DD-007 | HelpSteer2 intra | 96 | 0 | 0 | Sample only |
| DD-008 | oasst1 intra | 100 | 0 | 0 | Sample only |
| DD-009 | OpenWebMath ⊂ Proof-Pile-2 | Known | 100% | N/A | QUARANTINE |
| DD-010 | SWE-Gym ↔ OpenHands | Known | Env overlap | N/A | QUARANTINE |
| DD-011 | Nemotron-Pivot ↔ Terminal-Bench | Known | Task overlap | N/A | QUARANTINE |
| DD-012 | SWE-Gym ↔ SWE-bench_Verified | Known | 500 instances | N/A | QUARANTINE |
| DD-013 | Magicoder-OSS ↔ The Stack v2 | Potential | Unknown | Unknown | MONITOR |
| DD-014 | FineWeb-Edu ↔ oasst1 | Potential | Unknown | Unknown | MONITOR |
| DD-015 | FineWeb-Edu ↔ Code-Feedback | Potential | Unknown | Unknown | MONITOR |
| DD-016 | Global (all selected) | 106,308 | Unknown | Unknown | PENDING |
| DD-017 | Eval quarantine: SWE-bench | Designed | 0 | 0 | NOT IMPLEMENTED |
| DD-018 | Eval quarantine: Terminal-Bench | Designed | 0 | 0 | NOT IMPLEMENTED |
| DD-019 | Eval quarantine: GSM8K/MATH | Designed | 0 | 0 | NOT IMPLEMENTED |
| DD-020 | Eval quarantine: CyberMetric | Designed | 0 | 0 | NOT IMPLEMENTED |

---

## Recommendations

1. **Implement Phase 1 (exact hash) immediately** — low cost, high value, catches easy duplicates
2. **Implement benchmark quarantine before any training** — critical for eval integrity
3. **Run MinHash on FineWeb-Edu + OpenWebMath first** — largest prose sources, highest overlap risk
4. **Run AST fingerprint on Code-Feedback + Magicoder-OSS** — code overlap most damaging for specialization
5. **Log all dedup decisions** — reproducible audit trail required
6. **Re-measure budgets after dedup** — all current allocations are pre-dedup

---

*End of Deduplication Report*
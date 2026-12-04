# MICROCORE Revision 7.1 — Deduplication Report

**Audit Date:** 2026-11-17  
**Status:** CROSS-SOURCE DEDUPLICATION NOT YET RUN  
**All figures are PRE-DEDUP estimates.**

---

## Deduplication Strategy

| Level | Method | Threshold | Tools |
|---|---|---|---|
| Exact raw-record hash | SHA256(full_record) | Exact match | hashlib |
| Normalized text hash | SHA256(normalized_text) | Exact match | whitespace/case normalization |
| Code file hash | SHA256(source_code) | Exact match | AST normalization (tree-sitter) |
| Near-duplicate (prose) | MinHash LSH | Jaccard ≥ 0.9 | datasketch |
| Near-duplicate (code) | AST fingerprint + MinHash | Jaccard ≥ 0.85 | tree-sitter + datasketch |
| Repository/fork overlap | Git remote URL + commit | Same repo | GitHub API |
| Benchmark contamination | Hash-level quarantine | Exact match | SHA256(test_cases) |

---

## Known Overlaps (High Confidence)

| Source A | Source B | Overlap Type | Action |
|---|---|---|---|
| OpenWebMath | Proof-Pile-2 | Subset (100%) | QUARANTINE: Do not add Proof-Pile-2 |
| SWE-Gym | OpenHands-SFT | Derived (envs) | QUARANTINE: Hash-level vs SWE-bench |
| Nemotron-Pivot | Terminal-Bench | Derived (ATCB tasks) | QUARANTINE: Hash-level vs Terminal-Bench |
| SWE-Gym | SWE-bench_Verified | Same repos/tasks (500) | QUARANTINE: Hash-level vs eval |

---

## Rev 7.1 Improvements

1. **Case-preserving dedup**: Default lowercase=False for code (was True)
2. **Short-record safety**: Records < 5 words return None (was empty MinHash)
3. **Streaming**: stream_records() generator (was load all into RAM)
4. **Checkpoint support**: --checkpoint flag for resumable processing

---

## Projected Dedup Impact

| Stage | Pre-Dedup | Projected Unique (25% reduction) |
|---|---:|---:|
| Base Pretrain | ~2.56B (unique primary) | ~1.92B |
| Agent Adaptation | 180.7M | ~135M |
| SFT | 82.3M | ~62M |
| Preference | 8.1M | ~6M |

---

## Deduplication Validation Requirements

Before training:
- [ ] Exact hash dedup implemented and run on all selected sources
- [ ] MinHash LSH implemented for prose sources
- [ ] AST fingerprint implemented for code sources
- [ ] Benchmark quarantine implemented for all 5 eval sets
- [ ] Dedup logs produced
- [ ] Final unique token counts computed with MICROCORE tokenizer

---

*End of Deduplication Report*
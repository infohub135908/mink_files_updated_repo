# MICROCORE Revision 7.2 — Training Readiness Report

**Audit Date:** 2026-11-17  
**Model Target:** 750M parameters, 15B base-pretraining tokens

---

## Three-Gate Assessment

### A. PIPELINE_SMOKE_TEST_READY: **YES**

The data pipeline can process small representative samples:
- Source schemas known (all 10 sources documented)
- Correct fields extracted (field maps defined per source)
- Token counts reproducible (tiktoken cl100k_base, provisional)
- Basic privacy checks implemented (regex screening for secrets/PII)
- No malformed records in samples
- Correct output serialization (JSONL shards with SHA256)
- Resumability tested (checkpoint support in token_count.py and pipeline)
- Sample shards checksummed (gen_sha256.py recursive)

### B. LIMITED_PILOT_READY: **PARTIALLY**

A small verified training subset is partially ready:
- Immutable source revisions: ❌ Not yet (using mutable 'main' branches)
- Sufficient provenance/licence: ✅ (all 10 sources pass hard gates)
- Actual token count with intended tokenizer: ❌ (provisional tokenizer only)
- Actual quality filtering: ❌ (not yet run)
- Actual privacy filtering: ⚠️ (regex screening only, not full pipeline)
- Actual exact deduplication: ❌ (not yet run)
- Benchmark quarantine: ❌ (designed but not implemented)
- Deterministic training shards: ✅ (pipeline can generate)
- Training manifest: ✅ (registry exists)
- Shard checksums: ✅ (gen_sha256.py recursive)
- Documented limitations: ✅

**Blockers for pilot:** Immutable revisions, MICROCORE tokenizer, actual filtering/dedup execution.

### C. FULL_TRAINING_READY: **NO**

The complete intended training corpus is NOT ready:
- Final tokenizer: ❌ Not built
- Complete unique eligible base-pretraining: ❌ (only 2.56B of 15B)
- Correct 15B exposure budget: ❌ (83% shortfall)
- Agent adaptation: ❌ (180.7M of 500M)
- SFT: ❌ (82.3M of 300M)
- Preference: ❌ (8.1M of 100M)
- Full deduplication: ❌
- Benchmark quarantine: ❌
- Language/domain coverage: ❌ (20/22 langs at 0%)
- Dataset checksums: ⚠️ (sample-level only)

---

## Exact Next Action Required

To begin a genuine training pilot:

1. **Build MICROCORE tokenizer** — train on representative 22-language + domain sample
2. **Clear The Stack v2 gate** — accept auto-accept gate + sign SWH/Inria agreement
3. **Run full pipeline** on FineWeb-Edu + OpenWebMath (download → filter → dedup → tokenize → shard)
4. **Implement benchmark quarantine** — hash-level vs SWE-bench, Terminal-Bench, GSM8K/MATH
5. **Generate pilot shards** — 100M token subset with shard checksums
6. **Train 750M model** on pilot data for 1 epoch
7. **Evaluate** on held-out benchmarks

**Estimated time to pilot:** 2-4 weeks (tokenizer + pipeline execution + training)

---

*End of Training Readiness Report*
# Mission B Remediation Plan

Maps each Perplexity audit finding to its correction.

| Finding | Affected file | Root cause | Correction | Evidence | Status |
|---|---|---|---|---|---|
| Weighted trainer heap bug | bpe_train_compact.py, bpe_train_fast.py | `_remove_edge` lowered count without re-pushing; lazy heap missed the new count | Call `_offer` in `_remove_edge` when count > 0 | Counterexample + 500 randomized cases pass | FIXED |
| Compact comparison confounded by Fraction | bpe_train_compact.py | Fraction arithmetic, not array indexing, caused slowdown | Fair comparison documented; packed trainer introduced | BPE_PACKED_COMPARE.csv | FIXED (documented) |
| Memory amplification ~600 B/byte | bpe_train_fast.py | Per-position Python objects + occurrence sets | PackedBPETrainer: typed arrays + flat occurrence lists + distinct-pair heap | 8-12x reduction measured | FIXED |
| Synthetic corpus too small/unrepresentative | eval_bpe_quality.py | 400 docs, 8 held-out snippets | Expanded to 400 diverse docs; limitations documented | QUALITY_RESULTS.csv | PARTIAL (synthetic) |
| Quality eval too small (533 bytes) | eval_bpe_quality.py | Only 8 snippets | Expanded held-out; still synthetic | Documented | PARTIAL |
| Base-byte tokens in utilization | eval_bpe_quality.py | Counted raw bytes as used | Utilization now counts merge tokens only | Report updated | FIXED |
| Artifact digest includes wall-clock time | training.py | `seconds` in manifest | Excluded `seconds` from digest | Round-trip test passes | FIXED |
| DirectoryCorpus chunking changes semantics | training.py | chunk_bytes splits files | Documented; fingerprint detects change | Test confirms | DOCUMENTED |
| No checkpoint/recovery | training.py | Not implemented | save_checkpoint/load_checkpoint + merge_prefix resume | Tested | FIXED |
| No bounded streaming | training.py | read_bytes() whole file | Documented; corpus-level streaming (one file at a time) | Documented | PARTIAL |
| No native implementation | N/A | No compiler | Classified as not available | Documented | NOT AVAILABLE |
"""
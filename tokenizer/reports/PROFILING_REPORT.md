# Profiling report

## Reference BPE evidence

The profile used the fixed 512-entry byte-BPE artifact against a fresh 102,400-byte mixed synthetic input (`SHA-256 8735d275ac58e16d10ce7bc1385892e81933d5ce02ebd0846f4df980ea8fef7a`). It measured:

- 253 learned merge passes;
- 18,339,725 sequence-element scans;
- 18,295,977 pair comparisons;
- 253 output-list allocations;
- 58,652 final tokens;
- 2.9264 seconds in the explicitly instrumented merge loop.

This confirms repeated full-list scans and allocations are the primary BPE encoding bottleneck. Instrumentation is separate from the throughput timing data in `SCALABILITY_RESULTS.csv`.

## Other paths

Unigram's reference `_matches` constructs/hashes byte slices for each start/end candidate; the trie fast path removes that source of allocation. HBT retains regular-expression routing plus independent per-span BPE passes, explaining its lower compression and slow encoding on the mixed workload. No disproportionate HBT rewrite was justified.

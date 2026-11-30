# Optimization final verdict

## Verdict: REFERENCE-COMPATIBLE OPTIMIZATION VALIDATED

The primary targets are met for bounded CPU synthetic workloads:

- **Correctness:** fast BPE matched reference IDs, byte offsets, and decoded bytes over 1,005 generated inputs; incremental training yielded identical vocabularies and merge ordering; trie Unigram matched reference Viterbi outputs.
- **Encoder:** fast BPE improved 100KB synthetic encoding by 15.11×–21.47× without changing compression, and achieved a 17.27× speedup on the completed 1MB mixed synthetic retry. Trie Unigram improved its reference path by 1.88× on the 100KB mixed workload.
- **Trainer:** incremental BPE training improved the 100KB/512-entry mixed case by 8.37×, with a documented 49MB occurrence-index allocation cost.
- **Reproducibility:** source/reference hashes, deterministic stress-corpus seeds/hashes, raw results and unique run IDs are preserved.
- **Co-design:** model vocabulary counts and synthetic context implications are documented without modifying GQA.

## Candidate positions

Fast byte-BPE is the future compression/control candidate: it retains baseline tokenization and now avoids repeated global merge passes. Trie Unigram remains the fastest measured encoder but produces more tokens. HBT remains experimental: general synthetic tests provide no compression or throughput evidence to promote it.

## Remaining blockers

No representative approved corpus exists, no final vocabulary size is selected, and Python reference allocations/runtimes do not establish billion-token readiness. Rust is unavailable. The completed 1MB retry validates bounded CPU scaling for the selected paths, but 10MB and larger workloads still require streaming/optimized-only measurement. No GPU, production throughput, model-quality, or intelligence claim is made.

## Exact next five steps

1. Run fast-BPE-only streaming benchmarks at 1MB and then 10MB with separate bounded memory instrumentation.
2. Add compact occurrence indexes or spilling/checkpointing before attempting larger incremental-training corpora.
3. Profile fast BPE with a sampling profiler to identify heap/event allocation reductions.
4. When a Rust toolchain is available, implement only the proven event-driven BPE encoder and differentially test it against `bpe.py`.
5. Obtain and qualify an approved representative tokenizer-training corpus, then repeat the vocabulary sweep and downstream matched-model protocol.

## Git state

Branch `main`, baseline commit `6525212adec0b445d98de0cc8d6225515e35ae61`; all continuation work remains uncommitted and nothing was pushed. Original tokenizer references and historical CSVs were preserved.

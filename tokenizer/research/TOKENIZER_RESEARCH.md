# MINK tokenizer research

## Established findings

- Byte-level bases provide a fixed 256-symbol alphabet and can encode arbitrary byte strings without an unknown token. They are robust but can split UTF-8 characters internally; MINK therefore defines correctness over exact bytes, not per-token Unicode validity.
- BPE is a deterministic merge-based compression method. It offers transparent vocabulary growth but greedy merge application can be slower in a simple reference implementation and may favor globally common text fragments.
- Unigram tokenization selects a Viterbi segmentation under piece scores. It can make different segmentation trade-offs from BPE; the native prototype uses byte pieces as an unconditional fallback and EM-style score refinement.
- Byte fallback is valuable only if the byte IDs and decoding contract are explicit. Special/control IDs must be distinct from ordinary source bytes.
- Domain-aware pre-tokenization is a hypothesis, not a free improvement: protected/routed spans can prevent cross-boundary merges and add routing overhead.

## MINK-specific hypotheses

Technical identifiers, paths, hexadecimal values and configuration syntax may benefit from weighted vocabulary learning, but the synthetic data is insufficient to establish a production allocation. MINK-HBT tests a small, transparent version of this hypothesis: it losslessly routes byte spans and applies domain weights during BPE merge selection. It does not introduce any external vocabulary or pretrained artifact.

## Implications

The best synthetic compression result is not enough to choose the final tokenizer. A candidate must later be retrained on an approved representative corpus and evaluated with matched MINK model runs on equal raw bytes/documents and compute.

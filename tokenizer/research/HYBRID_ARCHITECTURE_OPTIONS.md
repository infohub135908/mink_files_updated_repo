# Hybrid architecture options

| Candidate | Native algorithm | Strength | Risk | Prototype status |
|---|---|---|---|---|
| A: Byte-BPE | 256 byte tokens plus deterministic pair merges | Lossless, simple, strongest synthetic compression at 512 | Greedy reference encoder slows as merge count grows | Implemented and tested |
| B: Byte-Unigram | 256 byte fallback plus frequency seeds, EM score refinement and Viterbi path | Fastest synthetic encoding in this implementation | Current pruning/scoring is a compact research implementation, not a full production Unigram trainer | Implemented and tested |
| C: MINK-HBT | Byte-BPE plus lossless path/identifier/hex/number/whitespace routing and weighted merge learning | Tests technical allocation without destroying bytes | More complexity; routing blocks cross-span merges and adds cost | Implemented and tested |

MINK-HBT differs materially from baseline BPE in both the training objective (domain weights) and inference segmentation (lossless router). It still did not outperform baseline BPE on the fixture suite, so it is not selected.

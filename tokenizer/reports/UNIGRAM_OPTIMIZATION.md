# Unigram optimization

`unigram_fast.py` builds a byte trie over the same pieces/scores and traverses valid prefixes directly. It retains reference Viterbi scoring and token-ID tie breaking.

The differential suite verified identical Viterbi IDs on 1,005 byte inputs. On the 102,400-byte mixed workload, the trie path reached 1,046,606 B/s versus 557,273 B/s for reference Unigram: **1.88×**. Traced peak allocation remained comparable at 22.7MB because dynamic-programming arrays still dominate.

The Unigram trainer/EM objective was intentionally not changed: this mission established matching/indexing performance, not an unverified new optimization objective.

# Mission B.3 — Tokenizer Quality and Vocabulary Evaluation Report

## 1. Method

Training corpus: 400 synthetic technical documents (~819 KB, seed 20261201),
generated from a varied technical word list. Held-out evaluation: 8 diverse
technical snippets (Python, Docker, assembly, CSS, stack traces, errors, math,
curl). Document-level split: training and eval share no identical documents.

## 2. Results

`benchmarks/mission_b3/QUALITY_RESULTS.csv`:

| Vocab size | Achieved | Merges | Tokens/byte | Bytes/token | Vocab used (eval) | Utilization % |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 253 | 0.8330 | 1.2005 | 88 | 17.19 |
| 1024 | 1024 | 765 | 0.8236 | 1.2141 | 88 | 8.59 |
| 2048 | 2048 | 1789 | 0.8180 | 1.2225 | 88 | 4.30 |
| 4096 | 4096 | 3837 | 0.8143 | 1.2281 | 89 | 2.17 |

## 3. Analysis

- Tokens/byte improves only ~2.2% from 512 to 4096 (0.833 -> 0.814).
- Vocab utilization on held-out data is low and falls sharply with size
  (17% at 512, 2.2% at 4096): most learned merges are not exercised by the
  eval set.
- Byte round-trip verified for all candidates (encode then decode reproduces
  input bytes exactly).
- Special tokens (PAD/BOS/EOS = 0/1/2) and raw bytes (3..258) preserved.

## 4. Recommendation

**Insufficient evidence for a definitive large-vocabulary recommendation.** On
this synthetic corpus, diminishing returns set in well before 1024: the
compression gain beyond 512 is small while vocabulary complexity and embedding
cost grow. A 512 vocabulary remains a defensible default for the current
corpus scale.

A definitive choice requires a larger, more representative held-out corpus
covering all target domains (programming languages, shell, assembly, HTML/CSS,
math, scientific computing) with a document-level split and leakage checks.
That corpus is not yet available in this repository.

## 5. Limitations

- Synthetic training and eval data; not representative of real MINK corpora.
- Small held-out set (8 snippets); utilization numbers are noisy.
- No per-domain breakdown (all domains pooled).
- No true language-model BPB/perplexity (tokenizer-only metrics).
- Vocab sizes beyond 4096 not reached (corpus exhaustion / memory).
"""
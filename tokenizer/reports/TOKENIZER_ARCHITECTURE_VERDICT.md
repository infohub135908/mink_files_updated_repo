# Tokenizer architecture verdict

## Verdict: CUSTOM TOKENIZER VALIDATED — HYBRID NOT SUPERIOR

This verdict is limited to native implementation correctness and the MINK-authored synthetic fixture suite. It does not claim production readiness or downstream model quality.

## What passed

- Custom byte-BPE, byte-Unigram, and MINK-HBT implementations contain no external tokenizer runtime or adopted vocabulary.
- All candidates reserve IDs 0–2 for pad/BOS/EOS and IDs 3–258 for bytes 0–255; ordinary `<|eos|>` source text remains ordinary bytes unless `allowed_special` is explicitly requested.
- Automated tests passed byte/random-byte/Unicode/code reconstruction, whitespace preservation, invalid UTF-8 byte decoding, offsets, vocabulary limits, deterministic training, serialization/reload, and stream/batch behavior.
- At requested 512 entries, actual vocabulary size was 512 for every candidate and all 20 fixture categories reconstructed exactly.

## Measured candidate outcome at 512 synthetic entries

| Candidate | Tokens / byte | Total tokens / 2,306 fixture bytes | Median encode bytes/s | Median decode bytes/s | Training seconds |
|---|---:|---:|---:|---:|---:|
| Native byte-BPE | 0.5451 | 1,257 | 51,330.8 | 6,128,584.6 | 5.3773 |
| Native byte-Unigram | 0.6496 | 1,498 | 640,122.9 | 5,061,546.3 | 1.6054 |
| MINK-HBT | 0.5911 | 1,363 | 41,387.3 | 6,022,007.1 | 11.1523 |

Byte-BPE is the fixture compression winner. Unigram is the reference implementation's encode-throughput winner. MINK-HBT compresses better than Unigram on this fixture but is 8.4% less compressed than BPE and slower than both alternatives in the reference runtime. It is therefore not selected.

## Vocabulary recommendation

No production size can be selected from this fixture. The smallest measured 320-entry prototype yields less compression than 512, but 16K–64K cannot be meaningfully learned or assessed from a 2.3KB fixture suite. Keep the model's 48K setting unchanged until an approved corpus supports a real sweep. The analytical co-design frontier makes 32K a future experimental point, not a selection.

## Remaining unverified claims

Production-corpus compression, technical domain coverage, vocabulary utilization at scale, optimized native runtime throughput, GPU preprocessing/training cost, model quality, and the final MINK vocabulary are all unverified.

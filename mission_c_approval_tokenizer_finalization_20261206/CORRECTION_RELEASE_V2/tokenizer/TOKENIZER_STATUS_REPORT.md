# MINK Tokenizer Status Report (Correction Release V2)

Generated: `2026-12-07T11:55:50Z`  
Approval gate: **A-08 — PENDING**

## Current status

- **Production tokenizer: NONE.** No tokenizer trained on an approved eligible corpus exists.
- **Production vocabulary: NONE.** The model vocabulary is 48,000; it is not a tokenizer choice.
- **MINK training tokens: `NOT_MEASURED`.** No eligible corpus and no production tokenizer.
- Model architecture: **unchanged**.

## Model contract (verified)

| Check | Value |
|---|---|
| Model vocabulary | 48,000 |
| 313M parameters | 313,467,904 (actual 313,467,904) |
| 41M pilot parameters | 41,103,872 (actual 41,103,872) |
| Tied embeddings | true |
| Special IDs | PAD=0, BOS=1, EOS=2, bytes 3..258 |
| Production tokenizer exists | false |

The **34/34** contract checks and the loss/gradient equivalence tests were run on
the **synthetic vocabulary-512 artifact** `byte_bpe_synthetic_v512.json`
(SHA-256 `12ac4feb...`). They validate the integration harness; they do **not**
validate a production tokenizer.

## Historical research (not production measurements)

| Algorithm | Vocab | Sample bytes | Bytes/token | Status |
|---|---:|---:|---:|---|
| byte_bpe | 8,192 | 403,607 | 3.3592 | historical B.3 sample |
| byte_bpe | 16,384 | 403,607 | 3.6362 | historical B.3 sample |

The B.3 sample is 403,607 bytes. These points are historical sample results, not
current production-corpus measurements. Byte-Unigram was not adequately tested on
the same approved real corpus; its synthetic throughput cannot be compared with
real-corpus BPE compression.

## Candidate experiment plan

- Algorithms: MINK byte-BPE and MINK byte-Unigram.
- Vocabulary sizes: 8,192; 16,384; 24,576; 32,768; 48,000.
- All candidates must use **identical** approved training and holdout data with
  hash-manifested project-level splits.
- Evaluation covers compression, vocabulary utilization, held-out gap, domain
  coverage (code, terminal/OS, cybersecurity, software engineering, computational
  science, mathematics, technical English), throughput, memory, training time,
  and tied-embedding parameter cost.
- Current status: **PLAN_READY_NOT_EXECUTED** — zero eligible records, zero bytes.

Tied-embedding cost at 48,000 × 1,024 = 49,152,000 parameters for the 313M config.
Smaller vocabularies reduce this cost; the plan records the exact deltas rather
than presuming 48K.

## Prohibited until A-08

Training a candidate on unapproved data, freezing/publishing a production
vocabulary, claiming synthetic v512 results as production validation, or using
GPT-Nano/unrelated pretrained tokenizer artifacts.

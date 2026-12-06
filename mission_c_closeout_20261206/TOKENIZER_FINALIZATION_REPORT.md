# MINK Tokenizer Finalization Report

**Status:** `PHASE_G_PARTIAL` — **NOT FINALIZED**
**Date:** 2026-12-06
**Scope:** MINK-native tokenizer only. No external tokenizer was trained, substituted, or used for token counting.
**Source tree:** `D:\code\mink\tokenizer` at HEAD `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` (branch `main`), unmodified; 187-file read-only snapshot retained at `source_snapshot/tokenizer`.

---

## 1. Decision

**No production MINK tokenizer was created.** The mission permits tokenizer finalization
only after the legal, privacy and benchmark gates close and an eligible corpus exists.
All three gates remain open, so no training run was performed and no token counts exist.

What *was* completed is the full implementation-contract verification and a real,
sourced comparison grid. This is deliberately labelled `PHASE_G_PARTIAL` and never
`READY`.

| Item | Result |
|---|---|
| Production tokenizer | **NONE** |
| Production vocabulary size | **NONE** |
| Tokenizer hash | **NONE** |
| MINK token counts | **NOT_MEASURED** |
| Contract checks (synthetic v512) | **34 / 34 PASS** |
| Real-corpus BPE points measured | 8,192 and 16,384 (prior B.3 sweep) |
| Grid points not run | all other 8 points |

## 2. Candidate grid

The required grid is Byte-BPE and Byte-Unigram at 8,192 / 16,384 / 24,576 / 32,768 / 48,000.

| Candidate | Vocab | Status | Bytes/token | Merge util | Held-out gap |
|---|---:|---|---:|---:|---:|
| `byte_bpe` | 8,192 | MEASURED (B.3 real, pooled_clean) | 3.3592 | 43.6% | +103.0% |
| `byte_bpe` | 16,384 | MEASURED (B.3 real, pooled_clean) | 3.6362 | 26.4% | +175.0% |
| `byte_bpe` | 24,576 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_bpe` | 32,768 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_bpe` | 48,000 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_unigram` | 8,192 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_unigram` | 16,384 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_unigram` | 24,576 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_unigram` | 32,768 | NOT_RUN — eligible corpus absent | — | — | — |
| `byte_unigram` | 48,000 | NOT_RUN — eligible corpus absent | — | — | — |

Full machine-readable grid: `TOKENIZER_CANDIDATE_COMPARISON.csv` (12 rows, including
the two measured synthetic-v512 rows).

The measured B.3 numbers are reused from
`reports/mission_b_finalization/b3_vocab_sweep.csv` and were **not** regenerated in
this mission. They show the expected trade-off: bytes/token rises while merge
utilisation collapses and the held-out gap widens sharply beyond 8K–16K.

## 3. What was actually verified

The 34-check contract suite (`scripts/verify_tokenizer_contract.py`) ran against the
synthetic `byte_bpe_synthetic_v512.json` artifact. Result: **34 / 34 pass, 0 fail**
(`audit/tokenizer_contract_check.json`).

Verified on the real MINK implementation:

- PAD = 0, BOS = 1, EOS = 2.
- Byte token IDs occupy exactly 3–258 (`byte_offset = 3`).
- `max_token_id == vocab_size - 1`.
- Byte-exact round-trip for empty text, code, SQL, CJK + emoji, shell, control bytes,
  a 5,000-character string, and all 256 byte values including invalid UTF-8
  (`b"\xff\xfe\x00\x80"`, `b"abc\xc3\x28"`).
- Literal `<|bos|>` spelling does **not** become control ID 1; explicit
  `allowed_special` returns exactly `[1]`.
- In-process determinism (same input → identical ids).
- Serialization round-trip and deterministic serialized hash.
- No EOS is injected by default (caller appends it).

This proves the implementation is contract-correct. It does **not** produce a
production tokenizer, and the synthetic artifact is explicitly marked
`SYNTHETIC_NON_PRODUCTION` in `model_integration_contract.json`.

## 4. Why training was not run

| Gate | State |
|---|---|
| Legal approval (41 acquired sources) | OPEN — `HUMAN_APPROVAL_REGISTER.csv` |
| Privacy clearance (layered scan + policy) | OPEN — see `PII_PRIVACY_POLICY.md` |
| Benchmark decontamination | OPEN — no authoritative eval manifest |
| Eligible corpus | DOES NOT EXIST |

Training a tokenizer on uncleared data would itself consume the corpus before the
gates close, and the mission forbids substituting a synthetic or sample-only
tokenizer for a production one. Therefore the only compliant action is to stop at
`PHASE_G_PARTIAL`.

## 5. Exact path to finalization

1. Close approvals A-01 … A-09.
2. Build an approved, versioned eligible corpus (per-domain manifests + hashes).
3. Train both algorithms at all five vocabulary sizes **on the full eligible
   corpus**, not a sample.
4. Select the best candidate against the real B/t and held-out-gap curve.
5. Re-run the 34-check suite and the model contract check on the frozen artifact.
6. Freeze `tokenizer_hash` and vocabulary size into the manifest.
7. Only then measure token counts.

## 6. Artifacts and hashes

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `byte_bpe_synthetic_v512.json` | 19,733 | `12ac4febc9c17ab04f0b24b06757fc594cb656641c145139c0c0376956d18fd0` |
| `mink_hbt_synthetic_v512.json` | 20,130 | `1555b39ca0a9a51ed6e8b7d0303a68174a086c502e027a47a78e4655f8db9f5a` |
| `mission_b_synthetic_v512.json` | 8,914 | `dd6852bb07f6cd847b5cce6c9cd4bf7d6675a3c6cc51640e7ab378e1878440ea` |

All three are synthetic, vocab 512, and not approved for training.

## 7. Verdict

**`PHASE_G_PARTIAL` — tokenizer implementation is contract-correct; production
finalization and token counting remain blocked by the legal, privacy, benchmark and
eligible-corpus gates.**

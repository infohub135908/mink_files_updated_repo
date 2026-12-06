# Model ⇄ Tokenizer Contract Report

**Date:** 2026-12-06
**Model source:** `D:\code\mink\mink_final_validation\src\gqa_model.py`
**Contract source:** `D:\code\mink\tokenizer\configs\vocabulary\model_integration_contract.json`
**Token status:** `NOT_MEASURED` (no production tokenizer exists)

All numbers below were recomputed from the actual source, not copied from a report.

---

## 1. Contract terms

| Term | Requirement | State |
|---|---|---|
| Serialization | `mink_tokenizer` version 1 | implemented |
| Special IDs | PAD=0, BOS=1, EOS=2 | verified 34/34 |
| Byte ID range | 3–258 | verified |
| Ordinary special strings | encoded as bytes; control IDs need `allowed_special` | verified |
| Document boundary | caller appends EOS; no implicit EOS | verified |
| Vocabulary equality | `model.vocab_size == tokenizer.vocab_size` | **VIOLATED** (see §3) |
| Input IDs | `torch.long` in `[0, vocab_size)` | enforced in `GQATransformer.forward` |
| Tied weights | embedding and output share one matrix | verified in source |

## 2. Parameter formula (verified from source)

`expected_parameter_count` (lines 114–117):

```
d, kv = d_model, kv_heads * (d_model // query_heads)
per_layer = d*d + 2*d*kv + d*d + 3*d*ffn_hidden + 2*d
total     = vocab_size*d + layers*per_layer + d
```

The final `+ d` is the RMSNorm gain. Cross-entropy output reuses
`self.embedding.weight` (`F.linear(self.norm(x), self.embedding.weight)`, line 110),
so there is **no separate output projection** — weights are tied.

**Verification of the formula** (instantiated on CPU):

| Config | Vocab | d | Layers | Formula | Actual `parameter_count` |
|---|---:|---:|---:|---:|---:|
| `GQAConfig()` default | 64 | 32 | 3 | 28,384 | **28,384** |
| `mink_41m_pilot_config` | 48,000 | 512 | 6 | 41,103,872 | — |
| `mink_313m_config` | 48,000 | 1,024 | 24 | 313,467,904 | — |

The tiny default model's actual parameter count equals the closed-form value
exactly (28,384 = 28,384).

## 3. Vocabulary sweep for the target model

Fixed body (all non-embedding parameters) at d=1024, 24 layers:
**264,315,904**. Total = `264,315,904 + 1,024 · V`.

| Vocab | Embedding params | Total params | Total (M) | Embedding share |
|---:|---:|---:|---:|---:|
| 8,192 | 8,388,608 | 272,704,512 | 272.70 | 3.08% |
| 16,384 | 16,777,216 | 281,093,120 | 281.09 | 5.97% |
| 24,576 | 25,165,824 | 289,481,728 | 289.48 | 8.69% |
| 32,768 | 33,554,432 | 297,870,336 | 297.87 | 11.26% |
| 48,000 | 49,152,000 | 313,467,904 | 313.47 | 15.68% |

## 4. The contract violation

- The model config declares `vocab_size = 48,000`.
- Every stored tokenizer artifact is `vocab_size = 512` (synthetic).
- The contract requires equality.

**Therefore no stored artifact can be paired with the model.** This is not a
correctness defect in either side; it is an unfinalized integration. A production
tokenizer must be trained at exactly 48,000 on an approved corpus, or the model
config must be changed to the chosen vocabulary — and the choice cannot be made
until the eligible corpus exists.

## 5. What is proven vs not proven

| Claim | Status |
|---|---|
| Formula matches instantiated tiny model | **PROVEN** (28,384 = 28,384) |
| Output reuses embedding weight | **PROVEN** (source line 110) |
| Model and tokenizer vocab match | **FALSE** (48,000 vs 512) |
| Production tokenizer exists | **FALSE** |
| Token counts measured | **FALSE** (`NOT_MEASURED`) |
| 300M training run executed | **NO** (out of scope and forbidden) |
| AMD GPU claim verified | **NO** (no GPU run attempted) |

## 6. Consequences

- No token count may be produced from the current artifacts.
- The finalizer's `final_accepted_mink_tokens = 0` is correct and must not be
  replaced with an estimate.
- UTF-8 byte totals (44,592,208,994) are provisional non-vocab accounting only and
  are **not** tokens.

## 7. Verdict

The GQA side of the contract is internally consistent and verified. The tokenizer
side is contract-correct at vocab 512 but unfinalized at the required vocab 48,000.
Integration is **BLOCKED** until a production tokenizer is trained and frozen.

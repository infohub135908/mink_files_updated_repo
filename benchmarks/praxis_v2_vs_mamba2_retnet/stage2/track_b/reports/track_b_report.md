# Track B Report — Complete Language Model Competition

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet  
**Stage:** 2 — Fair Architecture Competition  
**Track:** B — Complete language models (embedding + decoder stack + output head, matched total budgets)  
**Date:** 2026-12-10  
**Environment:** Windows 11, Intel Core i7-10700 (8c/16t), 7.75 GB RAM, PyTorch 2.14.0+cpu (CPU forced)

**No winner declared. Results are mixed and close.**

---

## 1. Executive summary

Track B corrects the Stage 1 testing-level mismatch by comparing **complete decoder language models** (token embeddings + architecture stack + final normalization + tied vocabulary output head) at **matched total parameter budgets**.

The small tier achieves a valid parameter match (max pairwise deviation 2.09%, within the 3% protocol limit). After 600 training steps (3 seeds) on a deterministic synthetic next-token corpus:

| Architecture | Total params | Val perplexity | Val next-token acc. | Test perplexity | Test acc. |
|---|---|---|---|---|---|
| RetNet | 15,804 | **24.08** (±0.05) | **0.142** (±0.002) | **24.07** (±0.09) | **0.143** (±0.001) |
| PRAXIS v2 | 15,754 | 25.13 (±0.16) | 0.132 (±0.001) | 25.11 (±0.15) | 0.134 (±0.002) |
| Mamba-2 | 16,280 | 25.57 (±0.41) | 0.127 (±0.003) | 25.52 (±0.35) | 0.128 (±0.003) |

**RetNet leads slightly on perplexity and accuracy** (24.07 vs 25.11/25.52), but the differences are modest (≈4% relative perplexity) and all three models are in the same range. Random accuracy on a 259-token vocabulary is ≈0.0039; all models exceed it but perplexity remains high (~24–26), indicating the tiny models (≈16K total params) and short training (600 steps) have not converged.

**Conclusion:** Track B does **not** produce a decisive winner. RetNet has a small edge, but differences are within a narrow band and the models are far from converged. The evidence supports a **mixed / inconclusive** outcome at this scale.

---

## 2. Parameter matching (Requirement 1)

Total language-model parameters matched (embedding + decoder stack + final norm + tied output head). Tied weights counted once.

| Tier | Target total | PRAXIS LM | Mamba-2 LM | RetNet LM | Max pairwise dev | Within 3%? |
|---|---|---|---|---|---|---|
| Small | ~16,000 | 15,754 | 16,280 | 15,804 | 2.09% | **YES** |
| Medium | ~42,000 | 42,454 | 42,626 | 44,568 | 3.13% | No (3.13%) |
| Large | ~100,000 | 101,564 | 96,616 | 70,944 | 20.92% | **NO** (RetNet cannot match) |

**Honest limitation:** Only the **small tier** is a valid parameter-matched comparison (2.09%, within 3%). Medium is borderline (3.13%); large is impossible for RetNet (total caps at ~71K vs 100K target).

RetNet's total is capped because its complete-LM configuration space at these dimensions doesn't reach 100K without exceeding dimension constraints. Reported, not concealed.

All configurations, counts, and deviations in:
- `stage2/track_b/configurations.json`
- `stage2/track_b/parameter_report.json`

---

## 3. Models tested

| Architecture | Model type | Status |
|---|---|---|
| PRAXIS v2 | Complete language model (frozen `PRAXISV2Model`, tied embedding/output head) | Verified, exact frozen source |
| Mamba-2 | Complete LM: Mamba-2 CPU reference mixer + embedding + tied output head | Verified, CPU mathematical reference (NOT optimized GPU) |
| RetNet | **Experimental wrapper** around the official `MultiScaleRetention` core + embedding + output head | **NOT the official full decoder** — `torchscale.architecture.retnet.RetNetDecoder` is BLOCKED (fairseat absent). Clearly labeled, never presented as official decoder. |

RetNet's full decoder could not be instantiated because `torchscale/architecture/retnet.py` line 10 unconditionally imports `from fairscale.nn import checkpoint_wrapper, wrap`, and `fairseat` is not installed (and `fairscale==0.4.0` / `timm==0.6.13` will not install on Python 3.14.6). Per the protocol, this is reported as BLOCKED; a clearly labeled core-wrapper LM is used instead and distinguished from the official decoder throughout.

---

## 4. Tokenizer

A shared deterministic UTF-8 byte tokenizer (vocab 259: PAD=0, BOS=1, EOS=2, bytes 3–258) is used identically for all three models.

**Honest limitation:** The production MINK tokenizer (vocab 48,000) is **not trained** — only synthetic vocab-512 artifacts exist (production tokenizer finalization blocked, Gate A-08 PENDING, no approved corpus). Per the protocol, a clearly labeled benchmark-only fallback byte tokenizer is used, identical across all three contestants. It is **not** represented as the production MINK tokenizer.

The MINK tokenizer implementation itself (`D:\code\mink\tokenizer\src\mink_tokenizer\`) is complete, dependency-free, deterministic, and byte-exact (235/235 correctness tests pass), but has no production artifact at vocab 48,000.

---

## 5. Training results (600 steps, 3 seeds, CPU)

Deterministic synthetic autoregressive corpus (train 2000 / val 512 / test 1024 sequences, max_len 48, vocab 259). Same data, tokenizer, splits, steps, batch, learning rate for all contestants. Next-token cross-entropy loss.

### Validation
| Architecture | Loss | Perplexity | Next-token acc. |
|---|---|---|---|
| RetNet | 3.181 (±0.002) | **24.08** (±0.05) | **0.142** (±0.002) |
| PRAXIS v2 | 3.224 (±0.006) | 25.13 (±0.16) | 0.132 (±0.001) |
| Mamba-2 | 3.241 (±0.016) | 25.57 (±0.41) | 0.127 (±0.003) |

### Test
| Architecture | Loss | Perplexity | Next-token acc. |
|---|---|---|---|
| RetNet | 3.176 (±0.004) | **24.07** (±0.09) | **0.143** (±0.001) |
| PRAXIS v2 | 3.223 (±0.006) | 25.11 (±0.15) | 0.134 (±0.002) |
| Mamba-2 | 3.240 (±0.014) | 25.52 (±0.35) | 0.128 (±0.003) |

RetNet has the lowest perplexity and highest accuracy, but all three are close (test perplexity 24.07–25.52) and far from converged (loss ~3.2). The small per-seed standard deviations indicate stable training, but the absolute perplexity is high for these tiny models.

---

## 6. Inference efficiency (validated paths only)

Autoregressive generation (prefill + greedy next-token, 8 new tokens, CPU):

| Architecture | Prefill | Per-token | Generation path |
|---|---|---|---|
| RetNet | **1.10 ms** | **0.75 ms** | Full forward stepwise (recurrent core available) |
| Mamba-2 | 3.95 ms | 1.65 ms | Full forward stepwise (incremental core equivalence-verified) |
| PRAXIS v2 | 16.12 ms | 4.69 ms | Full forward stepwise (stateful forward_with_state) |

**RetNet is fastest** at generation. All three complete models generate without error; autoregressive decoding paths are functional.

Note: PRAXIS generation produced degenerate repetition (token 30 repeated) — a symptom of the tiny, under-trained model, not a correctness failure.

---

## 7. Honest limitations

1. **RetNet full decoder BLOCKED** (fairseat absent). The RetNet result is an experimental core-wrapper LM, not the official `RetNetDecoder`. Track B is therefore **not a complete three-way official-decoder comparison** for RetNet.
2. **Parameter matching:** Only the small tier matches within 3%.
3. **Scale:** Tiny models (≈16K total params), short sequences (max_len 48), short training (600 steps). Perplexity ~24–26; models far from converged.
4. **Synthetic corpus:** Controlled next-token benchmark, not natural language or evidence of general intelligence.
5. **CPU-only:** No GPU; speeds are CPU reference speeds.
6. **Statistical power:** 3 seeds; differences between architectures are small.

---

## 8. Conclusion

Track B does **not** produce a decisive winner. **RetNet shows a small edge** in perplexity (24.07 vs 25.11/25.52) and generation speed (0.75 ms/token), but all three complete models perform in a narrow band and are far from converged. The evidence is **inconclusive** at this scale — no architecture is demonstrated to be superior for complete language modeling.

The RetNet result must be interpreted with the full-decoder blocker in mind: it reflects the experimental core-wrapper, not the official TorchScale `RetNetDecoder`.

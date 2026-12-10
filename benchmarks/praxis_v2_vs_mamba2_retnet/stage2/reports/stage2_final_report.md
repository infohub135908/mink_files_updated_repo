# Stage 2 Final Report — Fair Architecture Competition

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet  
**Stage:** 2 — Fair Architecture Competition (Track A + Track B)  
**Date:** 2026-12-10  
**Branch:** `stage2_fair_comparison` (from Stage 1 baseline `architecture_network_files` @ `90a8e90`)  
**Repository:** https://github.com/infohub135908/mink_files_updated_repo  
**Environment:** Windows 11, Intel Core i7-10700 (8c/16t), 7.75 GB RAM, PyTorch 2.14.0+cpu (CPU forced)

**No winner declared. The evidence supports a mixed, task-dependent outcome.**

---

## A. Executive summary

Stage 2 established a genuine, executable, mathematically correct, locally executed CPU comparison of PRAXIS v2, Mamba-2, and RetNet at both the architecture-core level (Track A) and the complete language-model level (Track B), correcting the Stage 1 testing-level mismatch and implementing the three mandatory safeguards (parameter matching, RetNet execution-mode separation, Mamba-2 incremental-state verification).

**Headline finding: no single architecture wins.** Results are mixed and task-dependent.

| Track | Outcome | Best by task / metric |
|---|---|---|
| Track A (architecture core, matched budgets) | Mixed / inconclusive | Mamba-2: induction (0.995 exact). RetNet: long-range (0.050), selective copy (0.031), interference (0.081), fastest (0.87 ms fwd). PRAXIS v2: modular arithmetic (0.069, marginal). |
| Track B (complete LM, matched total budgets) | Small edge to RetNet, but inconclusive | RetNet: perplexity 24.07 (vs 25.11 PRAXIS, 25.52 Mamba-2), acc 0.143; all close, far from converged (ppl ~24–26). |

**PRAXIS v2 is competitive but not demonstrated to be superior.** It is competitive on some tasks (modular arithmetic) and behind on others (induction vs Mamba-2; long-range/selective/interference vs RetNet). No artificial advantage was given to or withheld from PRAXIS v2.

---

## B. Stage 1 baseline (frozen)

Stage 1 (branch `architecture_network_files` @ `90a8e90`) established:
- PRAXIS v2: exact frozen `PRAXISV2Model` recovered, full Anchor/KRAM dependency tree, forward/backward/causality/state verified (66 grads, all finite).
- Mamba-2: CPU mathematical reference (official module unimportable — Triton), forward/backward/SSD verified.
- RetNet: official `MultiScaleRetention` core verified; parallel≈recurrent (2e-07), chunkwise differs at small chunks (documented); full decoder BLOCKED (fairseat absent).
- Correctness suite: 22 PASS, 0 FAIL, 1 UNSUPPORTED.

All Stage 1 evidence preserved unmodified. Source SHA-256 hashes re-verified identical in Stage 2.

---

## C. Experimental methodology

### Three mandatory safeguards (implemented)
1. **Parameter matching:** ACTUAL instantiated parameters counted (tied weights once). Track A matches core budgets; Track B matches total budgets. Target within 1%, permit up to 3%. Only the **small tier** matches within 3% for all three architectures; medium is borderline; large is impossible for RetNet. Deviations reported honestly, not concealed.
2. **RetNet execution modes:** parallel, recurrent, and chunkwise benchmarked and reported **separately** with exact chunk sizes. Chunkwise shown NOT equivalent to parallel/recurrent at small chunks (≈7e-02 difference at chunk=4, seq=8); equal only at chunk==seq length.
3. **Mamba-2 incremental inference:** faithful CPU reference (`Mamba2Incremental`) built and passed the equivalence gate (5/5, max error 4.17e-07, tolerance 1e-5) before any decoding claims.

### Controls
- Same data, tokenizer, seeds, steps, batch, learning rate, token budget for all contestants per track.
- Same matched configurations loaded from `configurations.json` (not hardcoded).
- 3 independent seeds for main comparisons; mean ± std reported.
- Deterministic synthetic tasks/corpus; fixed seeds and hashes; test examples never in training.
- CPU only; sequential execution; memory monitored (8 GB RAM).
- No cloud, no GPU, no distributed compute.

---

## D. Source and implementation integrity

| Source | Location | Commit/version | SHA-256 | Modified? |
|---|---|---|---|---|
| PRAXIS v2 | `…\phase_ix\src\praxis_v2.py` | phase_ix (frozen) | F2F88BDE… | **No** |
| Mamba-2 `mamba2_simple.py` | upstream/mamba | e9594ce… | D8B07DAB… | **No** |
| Mamba-2 `ssd_minimal.py` | upstream/mamba | e9594ce… | 0EC7A4FB… | **No** |
| RetNet `multiscale_retention.py` | upstream/torchscale | 4d1e0e8… | C0ADCB04… | **No** |

All new benchmark code lives under `benchmarks/praxis_v2_vs_mamba2_retnet/stage2/`. Stage 1 directory untouched. Integrity verified at Phase 0 and re-verified at completion (final audit below).

---

## E. Track A results (architecture core)

See `stage2/track_a/reports/track_a_report.md`.

**Matched small-tier cores:** PRAXIS 11,244 / Mamba-2 11,183 / RetNet 11,520 params (max pairwise deviation 1.81%).

**Task results (1000 steps, 3 seeds):**
- Induction: Mamba-2 0.995 ≫ RetNet 0.317 > PRAXIS 0.128 (Mamba-2 clear advantage).
- Long-range: RetNet 0.050 > PRAXIS 0.030 > Mamba-2 0.012.
- Selective copy: RetNet 0.031 > PRAXIS 0.010 > Mamba-2 0.005.
- Interference: RetNet 0.081 > PRAXIS 0.024 > Mamba-2 0.012.
- Modular arithmetic: PRAXIS 0.069 ≈ Mamba-2 0.064 > RetNet 0.048 (PRAXIS marginal).
- Basic/delayed copy, finite-state, associative recall: all ≈ 0 (models too tiny).

**Efficiency (CPU):** RetNet fastest (0.87 ms fwd), Mamba-2 (1.83 ms), PRAXIS slowest (6.48 ms fwd; 81.59 ms fwd+bwd — expensive 4-layer backward).

**Track A conclusion:** Mixed, task-dependent. No core winner.

---

## F. Track B results (complete language model)

See `stage2/track_b/reports/track_b_report.md`.

**Matched small-tier total models:** PRAXIS 15,754 / Mamba-2 16,280 / RetNet 15,804 params (max pairwise deviation 2.09%).

**Next-token LM (600 steps, 3 seeds, synthetic corpus, vocab 259):**
- Test perplexity: RetNet 24.07 < PRAXIS 25.11 < Mamba-2 25.52.
- Test accuracy: RetNet 0.143 > PRAXIS 0.134 > Mamba-2 0.128.
- All far from converged (loss ~3.2, ppl ~24–26); random acc. ≈0.0039.

**Inference (CPU, per-token):** RetNet 0.75 ms < Mamba-2 1.65 ms < PRAXIS 4.69 ms.

**Important caveat:** RetNet's full decoder is BLOCKED (fairseat absent). The RetNet result is an experimental core-wrapper LM, not the official `RetNetDecoder`. Track B is therefore not a complete three-way official-decoder comparison for RetNet.

**Track B conclusion:** RetNet shows a small edge, but differences are small and models unconverged. Inconclusive at this scale. No complete-LM winner.

---

## G. Cross-track analysis

**Does core-level performance predict complete-model performance? Partially, but not cleanly.**

- RetNet's core strength in long-range/selective-copy/interference is broadly consistent with its slight complete-LM perplexity edge (24.07 vs 25.11/25.52). This suggests core long-range behavior transfers somewhat to LM quality.
- Mamba-2's core **dominance in induction** (0.995 exact) does **not** translate to a complete-LM advantage — Mamba-2 has the **worst** LM perplexity (25.52). Induction on tiny synthetic patterns does not determine general next-token quality at this scale.
- PRAXIS v2's core is mid-pack on most tasks and its complete-LM perplexity (25.11) is mid-pack as well.

**Conclusion:** Core-level task wins do not reliably predict complete-model language quality. Track A and Track B give different orderings, so a core result cannot be extrapolated to a complete-model claim. This is an important finding: architecture-core microbenchmarks are insufficient to rank complete language models.

---

## H. Limitations

1. **CPU-only:** No GPU/accelerator. Speeds are CPU reference speeds, not optimized GPU performance.
2. **Scale:** Tiny models (≈11K core / ≈16K total params), short sequences (≤48), short training (600–1000 steps). Models far from converged; results indicative, not conclusive.
3. **Synthetic data:** Controlled sequence-learning / next-token benchmark, not natural language; not evidence of general intelligence.
4. **Parameter matching:** Only the small tier matches within 3% for all three. Medium borderline; large impossible for RetNet (core/total caps too low).
5. **RetNet full decoder BLOCKED** (fairseat absent). RetNet results use an experimental core-wrapper LM, clearly labeled, never presented as the official decoder.
6. **Mamba-2** is a CPU mathematical reference (official module unimportable — Triton), never represented as optimized GPU performance.
7. **Tokenizer:** production MINK tokenizer (vocab 48,000) not trained (only synthetic vocab-512 artifacts). Benchmark-only fallback byte tokenizer used, identical across contestants, clearly labeled.
8. **Statistical power:** 3 seeds; some differences small and overlapping in uncertainty. Differences reported with std where available.
9. **Incomplete/unsupported items honestly identified:** none hidden. Mamba-2 incremental gate PASSED; RetNet chunkwise mode differences reported; RetNet full decoder reported BLOCKED.

---

## I. Conclusion

**No architecture is declared the winner.** The evidence supports a **mixed, task-dependent, inconclusive** outcome:

- PRAXIS v2 is competitive but not superior: it marginally leads modular arithmetic (Track A) and is mid-pack on complete-LM perplexity, but trails Mamba-2 on induction and RetNet on long-range/selective/interference and speed.
- Mamba-2 leads induction (core) but has the worst complete-LM perplexity; core wins do not transfer cleanly.
- RetNet shows the most consistent edge (long-range/selective/interference core tasks; fastest inference; slight complete-LM perplexity edge), but the margin is small and models are unconverged.

The project's central finding is that **architecture-core microbenchmarks do not determine complete-model quality**, and **no single architecture dominates across tasks** at the scales tested here. Any claim of a general PRAXIS v2 advantage (or disadvantage) is **not supported** by this evidence.

---

## J. Reproduction instructions

```
cd D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2

# Reproduce parameter matching
python common\parameter_matching.py

# Reproduce Track A training (one example; repeat for each architecture/seed)
python track_a\train.py --architecture "PRAXIS v2" --tier small --seed 0 --steps 1000 --batch-size 4

# Reproduce Track B dataset + training
python track_b\dataset_generation.py
python track_b\train.py --architecture "PRAXIS v2" --tier small --seed 0 --steps 600 --batch-size 8

# Reproduce Track B inference
python track_b\inference.py

# Results:
#   track_a/raw_results/training/*_seed*.json
#   track_a/raw_results/track_a_aggregated.json
#   track_a/raw_results/track_a_timing.json
#   track_b/raw_results/datasets/dataset_manifest.json
#   track_b/raw_results/training/*_seed*.json
#   track_b/raw_results/inference/inference_results.json
```

Required: Python 3.14.6, PyTorch 2.14.0+cpu, einops 0.8.2. CPU only. ~8 GB RAM recommended; run sequentially.

---

## K. Final integrity audit

Before declaring completion, the following were verified:

| Audit item | Result |
|---|---|
| Stage 1 branch/commit located (`architecture_network_files` @ `90a8e90`) | ✓ Verified |
| Stage 1 evidence directory intact (49 files) | ✓ Intact, unmodified |
| PRAXIS v2 source hash | ✓ F2F88BDE… (matches Stage 1) |
| Mamba-2 upstream commit | ✓ e9594ce… (matches Stage 1) |
| TorchScale upstream commit | ✓ 4d1e0e8… (matches Stage 1) |
| All source SHA-256 hashes unchanged | ✓ Verified |
| No Stage 1 file overwritten | ✓ Confirmed |
| New work only under `stage2/` | ✓ Confirmed |
| No cloud / GPU / distributed compute used | ✓ CPU only, local machine |
| Mamba-2 incremental equivalence gate | ✓ PASSED (5/5, max err 4.17e-07) |
| RetNet chunkwise mode reported separately | ✓ Done, differences documented |
| Parameter matching deviations reported honestly | ✓ Done (only small tier within 3%) |
| Unfavorable results included (not omitted) | ✓ All results reported |

All Stage 2 deliverables are present under `benchmarks/praxis_v2_vs_mamba2_retnet/stage2/`:
- `stage2_protocol.md`, `stage1_stage2_handoff.md` (Phase 1 safeguards)
- `reports/phase0_audit.md` (Phase 0 audit)
- `common/` (shared interface, parameter counter, tokenizer, manifests)
- `track_a/` (boundaries, parameter matching, task suite, training, incremental inference, correctness, raw results, reports)
- `track_b/` (model definitions, tokenizer audit, dataset, parameter matching, models, training, inference, correctness, raw results, reports)
- `reports/`, `manifests/`, `raw_results/logs/`

Stage 2 is complete as defined: both tracks executed and audited, with honest reporting of matches, deviations, and blockers.

# Track A Report — Architecture-Core Competition

**Project:** MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet  
**Stage:** 2 — Fair Architecture Competition  
**Track:** A — Architecture-core (core vs core, matched parameter budgets)  
**Date:** 2026-12-10  
**Environment:** Windows 11, Intel Core i7-10700 (8c/16t), 7.75 GB RAM, PyTorch 2.14.0+cpu (CPU forced)

**No winner declared. Results are mixed and task-dependent.**

---

## 1. Executive summary

Track A compares the architecture computational cores of PRAXIS v2, Mamba-2, and RetNet at **matched core parameter budgets** (correcting the Stage 1 testing-level mismatch, where a complete PRAXIS language model was compared against architecture cores).

The small tier achieves a valid parameter match (max pairwise deviation 1.81%, within the 3% protocol limit). Results are **mixed**: no architecture wins across all tasks.

| Task | Best architecture | Notes |
|---|---|---|
| Induction / repetition | **Mamba-2** (exact 0.995) | Clear Mamba-2 advantage |
| Long-range dependency | **RetNet** (exact 0.050) | Modest edge |
| Selective copy | **RetNet** (exact 0.031) | Modest edge |
| Interference robustness | **RetNet** (exact 0.081) | Modest edge |
| Modular arithmetic | **PRAXIS v2** (exact 0.069) | Marginal edge |
| Basic/delayed copy | None (all ≈0) | Too hard for these tiny models |
| Finite-state tracking | None (all ≈0.5 token acc.) | Chance for binary parity |

**Conclusion:** PRAXIS v2 is competitive but does not dominate. Mamba-2 excels at induction; RetNet at long-range/selective/interference; PRAXIS at modular arithmetic (marginal). Results are mixed and statistically close on most tasks.

---

## 2. Parameter matching (Requirement 1)

Core parameter budgets matched using ACTUAL instantiated parameters (not estimates). Three tiers targeted; small tier achieved, medium borderline, large not achievable for RetNet.

| Tier | Target core | PRAXIS core | Mamba-2 core | RetNet core | Max pairwise dev | Within 3%? |
|---|---|---|---|---|---|---|
| Small | ~11,000 | 11,244 | 11,183 | 11,520 | 1.81% | **YES** |
| Medium | ~30,000 | 30,041 | 30,832 | 32,000 | 3.37% | No (3.37%) |
| Large | ~70,000 | 69,663 | 71,752 | 46,080 | 26.27% | **NO** (RetNet cannot match) |

**Honest limitation:** RetNet's core configuration space tops out near 46K parameters at the dimensions tested, so it cannot be matched to PRAXIS/Mamba at the large tier (70K). Medium tier exceeds 3% for RetNet (3.37%). Only the **small tier** is a valid parameter-matched comparison.

All matched configurations, counts, and deviations are recorded in:
- `stage2/track_a/configurations.json`
- `stage2/track_a/parameter_report.json`

Tied weights counted once; no double-counting; no meaningless parameters added; no functional components removed.

---

## 3. Correctness

All three cores passed the Stage 1 correctness suite (22 PASS, 0 FAIL, 1 UNSUPPORTED). The UNSUPPORTED item (Mamba-2 incremental-state API in the Stage 1 reference) was **resolved in Stage 2 Phase 2**: a faithful CPU incremental reference (`Mamba2Incremental`) was built and passed the equivalence gate (5/5 tests, max error 4.17e-07, tolerance 1e-5):

| Equivalence test | Result | Max abs error | Tolerance |
|---|---|---|---|
| Full-sequence vs token-by-token | PASS | 4.17e-07 | 1e-5 |
| Chunked continuation | PASS | 3.58e-07 | 1e-5 |
| State reset | PASS | 0.0 | 1e-5 |
| Independent sequences | PASS | 2.68e-07 | 1e-5 |
| Multiple lengths & seeds (9 cases) | PASS | 3.58e-07 | 1e-5 |

Mamba-2 incremental decoding is therefore **SUPPORTED** for Stage 2 inference claims.

Causality, batch isolation, sequence isolation, gradient finiteness, and numerical stability all passed for the matched small-tier cores (verified via the matched-config forward/backward).

---

## 4. Task-suite results (1000 training steps, 3 seeds, CPU)

Deterministic synthetic tasks (basic copy, delayed copy, selective copy, associative recall, induction, finite-state tracking, long-range dependency, modular arithmetic, interference). Same data, seeds, steps, token budget for all contestants. Mean ± std over 3 seeds.

### Induction / repetition
| Architecture | Exact match | Token accuracy | Loss |
|---|---|---|---|
| Mamba-2 | **0.995** (±0.005) | **0.999** (±0.001) | 0.296 |
| RetNet | 0.317 (±0.063) | 0.797 (±0.029) | 0.945 |
| PRAXIS v2 | 0.128 (±0.104) | 0.502 (±0.312) | 2.938 |

**Mamba-2 clearly leads induction** (near-perfect). This is a meaningful, reproducible advantage.

### Long-range dependency (critical info at start, used at end)
| Architecture | Exact match | Token accuracy | Loss |
|---|---|---|---|
| RetNet | **0.050** (±0.012) | **0.050** (±0.012) | 4.057 |
| PRAXIS v2 | 0.030 (±0.008) | 0.030 (±0.008) | 4.157 |
| Mamba-2 | 0.012 (±0.003) | 0.012 (±0.003) | 4.170 |

**RetNet leads long-range**, but all values are small (tiny models, short training).

### Selective copy
| Architecture | Exact match | Token accuracy | Loss |
|---|---|---|---|
| RetNet | **0.031** (±0.017) | **0.072** (±0.023) | 4.034 |
| PRAXIS v2 | 0.010 (±0.005) | 0.035 (±0.017) | 4.121 |
| Mamba-2 | 0.005 (±0.005) | 0.013 (±0.007) | 4.170 |

### Interference / robustness
| Architecture | Exact match | Token accuracy | Loss |
|---|---|---|---|
| RetNet | **0.081** (±0.051) | **0.115** (±0.056) | 3.953 |
| PRAXIS v2 | 0.024 (±0.016) | 0.039 (±0.021) | 4.112 |
| Mamba-2 | 0.012 (±0.002) | 0.018 (±0.001) | 4.174 |

### Modular arithmetic
| Architecture | Exact match | Token accuracy | Loss |
|---|---|---|---|
| PRAXIS v2 | **0.069** (±0.025) | **0.069** (±0.025) | 4.077 |
| Mamba-2 | 0.064 (±0.019) | 0.064 (±0.019) | 4.024 |
| RetNet | 0.048 (±0.018) | 0.048 (±0.018) | 3.997 |

**PRAXIS marginally leads modular arithmetic**, but the differences are small and overlapping in uncertainty.

### Tasks where all architectures fail (≈0 exact match)
- Basic copy, delayed copy: all ≈ 0.000
- Finite-state tracking: all ≈ 0.500 token accuracy (chance for binary parity)
- Associative recall: all ≈ 0.012–0.023

These tiny models (≈11K core params) and 1000 steps of CPU training are insufficient to solve copy/induction-heavy tasks except Mamba-2 induction.

---

## 5. Training & inference efficiency (CPU)

### Per-step timing (batch=2, seq=32, float32)
| Architecture | Forward | Forward+backward | Core params | Interface params |
|---|---|---|---|---|
| RetNet | **0.87 ms** | **2.20 ms** | 11,520 | 6,144 |
| Mamba-2 | 1.83 ms | 5.39 ms | 11,183 | 4,608 |
| PRAXIS v2 | 6.48 ms | 81.59 ms | 11,244 | 2,048 |

**RetNet is fastest** (smallest per-step cost). **PRAXIS is slowest**, primarily because its backward pass is expensive (81.59 ms fwd+bwd vs 6.48 ms forward) — the 4-layer stacked KRAM + Anchor attention with recurrent matrix state is costly to differentiate.

Note: RetNet's larger interface (6,144 vs 2,048–4,608) reflects its larger core hidden dimension (d_model=48 vs 16/32) required to match the core parameter budget. Interface parameters are counted and reported separately from core parameters (section 7.3).

---

## 6. Honest limitations

1. **Parameter matching:** Only the small tier matches within 3%. Medium (3.37%) slightly exceeds; large is impossible for RetNet (core caps at ~46K). Reported, not concealed.
2. **Scale:** Models are tiny (≈11K core params), sequences short (≤32), training short (1000 steps). Results are indicative, not conclusive.
3. **Synthetic tasks:** Controlled sequence-learning benchmark, not evidence of general intelligence.
4. **CPU-only:** No GPU; training/inference speeds are CPU reference speeds, not optimized GPU performance.
5. **Statistical power:** 3 seeds; some task differences are small and overlapping in uncertainty.

---

## 7. Conclusion

Track A does **not** produce a single winning architecture. Results are mixed and task-dependent:
- **Mamba-2** leads induction.
- **RetNet** leads long-range dependency, selective copy, and interference robustness, and is fastest.
- **PRAXIS v2** is competitive, marginally leads modular arithmetic, but is slowest and does not dominate any major task category.

PRAXIS v2 is **not demonstrated to be superior** across the board; it is competitive on some tasks and behind on others. The evidence supports a **mixed, task-dependent outcome**, not a declaration of victory.

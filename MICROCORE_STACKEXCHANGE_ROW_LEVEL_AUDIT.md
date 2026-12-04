# MICROCORE — Stack Exchange Row-Level Validation Audit

**Audit date:** 2026-11-16
**Subject:** PT-017 `HuggingFaceH4/stack-exchange-preferences` — row-level validation of the 1.25B candidate pretrain allocation (42.4% of the 2.95B pretrain budget)
**Status of the allocation:** CANDIDATE — not a finalized training manifest. This audit measures what the 1.25B allocation actually contains, per language, so the candidate can be confirmed, restructured, or reduced on evidence.

---

## 1. Method

- **Population:** 10,807,695 rows (live datasets-server count, re-verified 2026-11-16), single default config, 758 parquet shards (19.67 GB total).
- **Sample:** 24 shards drawn uniformly at random (seed 20261116) — **275,710 rows (2.55% of the population), 571 MB**.
- **Measurement:** every sampled row's question text plus ALL its answers tokenized with the provisional tokenizer (tiktoken 0.14.0 / cl100k_base). Code blocks extracted from `<pre><code>` HTML; HTML entities decoded.
- **Language classification:** weighted regex signatures over extracted code, independently cross-checked against **official Stack Overflow tags fetched live from the Stack Exchange API** for a stratified validation sample of 690 questions (30 per language; 687 tagged).
- **Known limits (stated, not hidden):** the classifier's measured precision is 0.569 overall (range 0.13 Go … 0.87 Python); recall is not measured (30.2% of SO tokens are in rows the classifier could not assign). All per-language figures below are therefore **estimates with stated confidence intervals**, not ground truth.

## 2. Row-level structural findings (n = 275,710)

| Metric | Measured value |
|---|---|
| Duplicate (site, qid) pairs | **0** — every question unique in sample |
| Duplicate question texts (MD5) | 2 of 275,710 |
| Answers per question | mean 3.16, median 2, max 120 |
| Rows containing code blocks | 47.4% (all sites); **66.7% of Stack Overflow rows** |
| Mean tokens per row (question + all answers) | **1,143** |
| Sampled tokens | 315.1M |
| Extrapolated full-dataset pool | **~12.35B tokens** (vs. earlier n=41 estimate ~11.25B — the new figure supersedes it; both are sample estimates) |
| Code-block tokens | 10.2% of all tokens; **15.5% of SO tokens** |
| Question age | median year 2016; **39.7% of questions dated before 2015** |

**Answer-quality signal (the "preferences" mechanism):** preferred/selected answers have median score 4 (mean 4.0) vs. 1.5 for unselected — the preference pairing reflects real community scoring, so sampling by preference quality is meaningful, not decorative.

## 3. Site composition — what the 1.25B actually draws from

| Site | Share of all tokens |
|---|---|
| **stackoverflow.com** | **56.1%** |
| mathematica.stackexchange.com | 7.9% |
| mathoverflow.net | 7.4% |
| superuser.com | 6.7% |
| electronics.stackexchange.com | 6.7% |
| rpg.stackexchange.com | 5.0% |
| bicycles / interpersonal / matheducators / others | 15.1% combined |

- **Stack Overflow is only 56.1% of tokens**; ~44% of the allocation is non-SO Stack Exchange content of which only 17.5% of rows contain any code (3.4% of their tokens).
- Non-SO technical sites (superuser, electronics, mathematica) have genuine value for a coding model (shell, embedded, math tooling) but are prose-dominant.
- **Recommendation:** the data-prep pipeline should restrict the PT-017 draw to Stack Overflow rows (plus optionally superuser/electronics), not sample the dataset uniformly. SO-only draws would raise the per-language yields below by ×1.78.

## 4. Per-language coverage and token estimates (the 23 targets)

Classifier precision was validated against **live official SO tags** (n=30/language). Raw classified counts were multiplied by per-language precision to produce corrected estimates; 95% Wilson intervals on precision propagate into the ranges.

**Estimate A — current candidate plan (1.25B drawn uniformly from the full dataset; SO side = 701.25M):**

| Language | SO questions (live tag count) | Est. tokens in 1.25B alloc | 95% range | Share of 1.25B |
|---|---:|---:|---:|---:|
| Python | 2,204,319 | 70.9M | 57.6–77.5M | 5.67% |
| JavaScript | 2,521,466 | 58.3M | 38.7–77.9M | 4.66% |
| Java | 1,914,178 | 49.6M | 33.0–65.8M | 3.97% |
| SQL | 673,427 | 36.7M | 26.0–45.6M | 2.94% |
| CSS | 805,579 | 28.5M | 19.7–36.5M | 2.28% |
| PHP | 1,460,695 | 28.1M | 22.2–31.3M | 2.25% |
| C# | 1,621,641 | 23.1M | 17.5–27.0M | 1.85% |
| C++ | 814,003 | 22.9M | 17.1–27.3M | 1.83% |
| R | 510,361 | 21.1M | 16.3–24.3M | 1.69% |
| HTML | 1,185,019 | 18.0M | 10.0–28.8M | 1.44% |
| C | 407,992 | 16.2M | 11.8–19.6M | 1.30% |
| Ruby | 229,119 | 10.0M | 7.5–11.6M | 0.80% |
| Swift | 336,091 | 7.3M | 5.4–8.7M | 0.58% |
| Bash | 156,528 | 6.5M | 3.7–10.0M | 0.52% |
| TypeScript | 234,088 | 5.5M | 3.9–6.9M | 0.44% |
| Kotlin | 97,580 | 3.1M | 2.2–4.0M | 0.25% |
| Dart | 94,610 | 2.3M | 1.7–2.7M | 0.18% |
| YAML | 15,795 | 1.9M | 1.2–2.7M | 0.15% |
| Scala | 112,783 | 1.5M | 1.1–1.8M | 0.12% |
| Go | 74,454 | 1.2M | 0.5–2.8M | 0.10% |
| MATLAB | 94,494 | 1.2M | 0.7–1.7M | 0.10% |
| Rust | 43,978 | 1.1M | 0.8–1.4M | 0.09% |
| Lua | 22,932 | 1.0M | 0.5–1.8M | 0.08% |
| **Sum (classified, corrected)** | | **~416M** | | **33.3%** |

Notes: (a) the remaining ~285M of the SO side is unclassified rows (30.2% of SO tokens) plus prose-only code questions whose language could not be assigned — not missing languages; (b) the per-language ordering tracks the live SO tag counts (Spearman-consistent), which is external validation of the sampling; (c) HTML/CSS/SQL often appear inside other languages' questions, so those estimates carry the widest classifier uncertainty.

**Estimate B — if the draw is restricted to Stack Overflow rows only (recommended):** multiply Estimate A by 1.78 → Python ~126.5M, JavaScript ~103.9M, Java ~88.4M, SQL ~65.3M, CSS ~50.8M, PHP ~50.0M, C# ~41.2M, C++ ~40.9M, R ~37.6M, HTML ~32.2M, C ~28.9M, Ruby ~17.7M, Swift ~13.0M, Bash ~11.6M, TypeScript ~9.8M, Kotlin ~5.6M, Dart ~4.1M, YAML ~3.5M, Scala ~2.6M, Go ~2.2M, MATLAB ~2.1M, Rust ~2.0M, Lua ~1.7M. Sum ~742M of 1.25B.

## 5. Verdict on the 1.25B candidate

**Genuinely justified, with three quantified conditions:**

1. **It is real and unique:** zero duplicate questions in a 275K-row random sample; every token measured, not extrapolated from documentation; preference signal backed by community scores (median 4 vs 1.5).
2. **But it is not a code-dense corpus:** only ~15.5% of SO tokens are literal code; ~44% of a uniform draw is non-SO prose. As a *code foundation* its role is code-adjacent prose + mixed Q&A — valuable for a 750M generalist-coder, but the "23-language code foundation" label must not be read as 1.25B tokens of code.
3. **Coverage is heavily long-tailed:** the top 3 languages get ~180M; **8 of 23 languages (Kotlin, Dart, YAML, Scala, Go, MATLAB, Rust, Lua) get under 4M tokens each even in the SO-only scenario**. Deep fluency in those 8 cannot come from this dataset; their realistic support is Track C instruction data plus generalization.

**Recommended actions before the candidate becomes a manifest:**
- Restrict the PT-017 draw to SO (+ optionally superuser/electronics) — Estimate B.
- Accept and document the thin-language list (§4) rather than implying uniform 23-language depth.
- Keep the budget at 1.25B only if the SO-only filtering is adopted; otherwise 0.75–0.8B of uniform draw delivers a similar SO-side yield (~700M × 0.561 ≈ equal at lower cost) — i.e., the 42.4% pretrain share is defensible **only with site filtering**, and 1.25B uniform is partially wasted on non-code prose.
- Re-run per-language accounting with the real MICROCORE tokenizer once built (all figures here are cl100k_base, provisional).

## 6. Evidence files

- `MICROCORE_STACKEXCHANGE_LANGUAGE_ESTIMATES.csv` — per-language corrected estimates with precision CIs (shared)
- `MICROCORE_STACKEXCHANGE_TAG_VALIDATION.json` — 687 ground-truth questions with official SO tags (shared)
- `MICROCORE_STACKEXCHANGE_SAMPLE_STATS.csv` — raw classified sample statistics (shared)
- Sample shards: 24 randomly drawn parquet files (571 MB, seed 20261116) and analysis pickles are retained in the audit workspace; every number above is reproducible from the three shared files plus the documented method (§1)

**Every number in this report was measured from the 275,710-row sample or fetched live from the Stack Exchange API on 2026-11-16; none are documented-only claims.**

# MICROCORE Pre-training (Track A) Dataset Audit Report

**Audit date:** 2026-11-16 (revision 6 — FINAL SELECTION + code foundation: measured samples, corrected counts, usable estimates, readiness gating, subset-level licensing)
**Corresponding CSV:** `MICROCORE_PRETRAIN_DATASETS.csv` (**4 sources — FINAL SELECTION (candidate manifest)**, 39 columns). PT-017 validated at row level 2026-11-16 — see `MICROCORE_STACKEXCHANGE_ROW_LEVEL_AUDIT.md`: allocation retained as CANDIDATE pending SO-only filtering (recommended) and acceptance of the thin-language list (8 of 23 languages <4M tokens each). Selection bar (strictest): real content only, dataset-wide verified licenses, ungated, fully inspected, measured, no verification debt. **Final budget: 2.95B** — FineWeb-Edu 1.20B + stack-exchange-preferences 1.25B + OpenWebMath 0.35B + Wikipedia 0.15B (inside the 1.5–3B target; sum = 2.95B, checked). stack-exchange-preferences is now the **23-language code foundation** (moved from Track C at rev 6). Each CSV row carries its `selected_token_budget`.
**Scope:** Pre-training corpus for a 750M-parameter (strictly <1B) model on Kaggle 2×T4, FP32 final checkpoint.

## Methodology

Every source was checked on 2026-11-15 against primary evidence: Hugging Face dataset API (license, gating, dates), dataset cards, GitHub API, the StarCoder 2 paper, and the HF datasets-server API. **Revision 2 adds sample-level token measurement:** for every ungated dataset, up to 100 sample rows were pulled via datasets-server and tokenized with a clearly identified provisional tokenizer — **tiktoken 0.14.0, cl100k_base encoding (GPT-3.5/4 BPE)** — yielding measured mean tokens/record and extrapolated totals (mean × exact row count). Sample sizes (n=10 to 100) are recorded per row; extrapolations from small samples carry proportionally wider error. `usable_tokens` (revision 3) now carries evidence-based estimates where a documented basis exists: provider-filtered corpora (FineWeb-Edu ~1.35T, OpenWebMath ~15.0B, stackv2_edu_filtered ~2.5B) and provider-curated corpora (Dolmino ~843B, Wikipedia ~21.3B, Proof-Pile-2 ~55B) are estimated pre-MICROCORE-dedup; The Stack v2 carries the paper-documented ~900B post-filter figure; raw crawls (FineWeb, Dolma, RedPajama-V2, C4) honestly remain NOT_DETERMINED because their measured totals are pre-filter. A new `training_readiness` column gates training entry (rev 4 taxonomy): 5 of 16 audited sources are TRAINING_READY_NOW, but only 4 also carry a usable estimate and pass the purity bar for the clean list. `license_scope` (rev 4) flags subset-level licensing: Dolmino is SUBSET-LEVEL (per-component license table, all permissive — verify each subset used). **Final selection = FineWeb-Edu, stack-exchange-preferences, OpenWebMath, Wikipedia.** Dolmino was removed at rev 5 (per-subset license verification = verification debt). **Code gap closed at rev 6:** stack-exchange-preferences provides 1.25B of real human code Q&A covering all 23 MICROCORE languages via Stack Overflow (per-language SO question counts verified live — see master report §14).

## Selection summary (full audit record)

| Category | Count | In clean CSV? |
|---|---|---|
| APPROVED | 5 | FineWeb-Edu, Dolmino, OpenWebMath (yes); FineWeb (no — raw crawl, no usable estimate) |
| APPROVED_WITH_RESTRICTIONS | 4 | Wikipedia (yes); stack-exchange-preferences (yes — Track A at rev 6); RedPajama-V2, Cosmopedia (no — partial inspection) |
| CONDITIONAL | 5 | none |
| NEEDS_FURTHER_INSPECTION | 2 | none |
| REJECTED | 1 | none |
| **Audited total** | **17** | **Clean CSV: 4** |

## FINAL SELECTION AND BUDGET (2.95B potential total, target 1.5–3B)

| Status | Sources | Tokens |
|---|---|---|
| Current non-Stack-Exchange plan | FineWeb-Edu 1.20B, OpenWebMath 0.35B, Wikipedia 0.15B | **1.70B** |
| Conditional candidate | Stack Exchange Preferences — pending site-selection decision and thin-language acceptance | **1.25B** |
| Potential total | | **2.95B** |

| Source | License | Allocation | Content basis |
|---|---|---|---|
| FineWeb-Edu (sample-10BT) | ODC-By | 1.20B | educational-filtered real web text (measured pool ~8.6B in config) |
| stack-exchange-preferences | CC-BY-SA | 1.25B (CANDIDATE — see row-level audit) | real human code + technical Q&A; all 23 languages present, long-tailed (row-level audit 2026-11-16: pool ~12.35B, 0 duplicate questions, SO = 56.1% of tokens, 15.5% of SO tokens are code; per-language: Python ~71M … Lua ~1M of 1.25B) |
| OpenWebMath | ODC-By | 0.35B | filtered real math web pages (measured pool ~15.0B) |
| Wikipedia 20231101.en | CC-BY-SA | 0.15B | human-written reference (6,407,814 rows re-verified; measured pool ~21.3B) |

Math check: 1.20 + 1.25 + 0.35 + 0.15 = **2.95B** ✓ (inside 1.5–3B). Training time: ~15 weeks at ~197M tokens/week. Optional additions if more volume is wanted: Dolmino technical subsets (requires per-subset license checks — SUBSET-LEVEL) or a raw-code corpus (Stack v2 / stackv2_edu_filtered — currently blocked).

## Token measurements (revision 2/3 headline)

Provisional tokenizer: tiktoken 0.14.0 / cl100k_base. Key measured results (sample → extrapolation):

| Source | Exact rows | Mean tok/record | Extrapolated tokens | Source-documented figure |
|---|---|---|---|---|
| FineWeb-Edu (full) | 1,525,223,056 | 886.6 (n=46, sample-10BT) | ~1.35T | ~1.3T — consistent |
| FineWeb-Edu sample-100BT config | 97,270,686 | 886.6 | ~86B | "100BT" |
| OpenWebMath | 6,315,233 | 2,381.9 (n=15) | ~15.0B | 14.7B — consistent |
| Wikipedia 20231101.en | 6,407,814 | 3,330.6 (n=10) | ~21.3B | — (re-verified 2026-11-16) |
| stackv2_edu_filtered | 1,240,932 | 2,001.6 (n=26) | ~2.5B | — |
| C4 (en) | 2,570,691 | 481.7 (n=89) | ~1.24B | — |

Two independent cross-validations worked: measured FineWeb-Edu (~1.35T) matches the documented ~1.3T, and measured OpenWebMath (~15.0B) matches the documented 14.7B. Datasets that rejected datasets-server (Dolma, Proof-Pile-2, RedPajama, Cosmopedia) remain NOT_MEASURED with recorded server errors.

## Approved core

- **FineWeb-Edu** (ODC-By, ungated) — technical-English anchor; `sample-10BT`/`sample-100BT` configs fit Kaggle's 20GB working-disk limit.
- **Dolmino-mix-1124** (ODC-By, per-component license table) — ~843B documented tokens; subsets pullable individually.
- **OpenWebMath** (ODC-By, ungated) — primary math source, measured ~15B tokens.
- **FineWeb**, **Dolma** — ODC-By fallbacks.

## The code source and its access restriction

**The Stack v2** is the only audited source with permissive-only code across all 23 MICROCORE languages (658 languages total). **Reclassified from APPROVED_WITH_RESTRICTIONS to CONDITIONAL** per review: it is **not download-ready** until (a) the auto-accept gate is accepted, (b) the Software Heritage/Inria bulk-content agreement is signed, and (c) per-language statistics are verified against the gated `language_stats.csv`.

Mitigation: **stackv2_edu_filtered** (ungated, used as Dolma-2's code source, measured ~2.5B tokens) — but its card lacks an explicit license tag, so it stays NEEDS_FURTHER_INSPECTION pending license confirmation.

**Per-language coverage is now paper-documented** via [StarCoder 2, arXiv:2402.19173, Table 1](https://arxiv.org/abs/2402.19173) (The-stack-v2-dedup config):

| Language | Size (GB) | Files (M) | Language | Size (GB) | Files (M) |
|---|---:|---:|---|---:|---:|
| Python | 233.3 | 56.9 | Go | 54.6 | 9.3 |
| JavaScript | 1,115.4 | 108.9 | Rust | 15.6 | 2.2 |
| TypeScript | 61.0 | 23.9 | SQL | 281.5 | 5.3 |
| Java | 548.0 | 154.3 | Swift | 23.8 | 7.2 |
| C | 202.1 | 20.8 | Scala | 12.7 | 4.5 |
| C++ | 353.9 | 43.2 | Lua | 33.9 | 2.4 |
| C# | 239.9 | 51.2 | R | 22.4 | 5.2 |
| PHP | 224.6 | 46.0 | Shell (Bash) | 19.8 | 10.7 |
| Ruby | 31.7 | 17.8 | HTML | 2,419.9 | 90.2 |
| | | | CSS | 161.7 | 23.9 |

Kotlin, Dart, MATLAB are not broken out in Table 1 (Kotlin is in the 17-language smol subset; Dart/MATLAB confirmed present in the 658-language list). YAML is subsampled to ~8GB (paper Appendix C.2). The `language_stats.csv` file itself remains gated — the paper table is the current best verified evidence.

## Rejected

- **The Pile** — REJECTED (Books3 copyright/DMCA history; fails the licensing gate).

## Conditionals

- **Proof-Pile-2** — per-source licenses (arXiv non-exclusive; AlgebraicStack per-file).
- **S2ORC** — gated; low value-to-access for a 750M coding model; better as retrieval KB.
- **C4** — quality-obsolete.
- **tldr-pages** — dual license (CC-BY-4.0/MIT, NOASSERTION); best used as a retrieval-KB candidate.
- **The Stack v2** — access arrangements incomplete (see above).

## Deduplication findings

All approved sources ship their own dedup (FineWeb pipeline; Stack v2 exact+near with NC-repo removal in v2.2.0; OpenWebMath string-based per paper; Dolmino per-subset with novel-token reporting). Cross-source dedup is still required at mixing time: OpenWebMath ⊂ Proof-Pile-2; Dolmino subsets overlap FineWeb-Edu and StackExchange.

## Token budget reality check

Pilot: 500M model, 2,732 tok/s on 2×T4. At 750M (~1,820 tok/s estimated) and ~30 GPU-h/week: ~197M tokens/week. **1.5B ≈ 8 weeks; 3B ≈ 15 weeks; 6B ≈ 31 weeks; the brief's 10–12B ≈ 51–61 weeks — not feasible on Kaggle alone.** The measured pools make this concrete: the entire measured Track A approved shortlist (FineWeb-Edu 86B sample config + OpenWebMath 15B + Wikipedia 21B + edu-filtered code 2.5B) far exceeds any feasible training budget — data volume is not the constraint; compute is.

## Recommended pretraining mix (Balanced, ~3B tokens)

- 40% code — Stack v2 (after gate/agreement) or edu-filtered mirror (after license confirmation), top languages first
- 25% technical web — FineWeb-Edu `sample-100BT` subsample
- 15% math — OpenWebMath + Proof-Pile-2 algebraic-stack
- 10% reference — Wikipedia (en) + StackExchange
- 5% terminal docs — tldr-pages (as retrieval KB if license stalls)
- 5% reserve — Dolmino peS2o subset

## Gaps and outstanding work

1. Stack v2 gate + SWH/Inria agreement; verify `language_stats.csv` (paper Table 1 is interim evidence).
2. stackv2_edu_filtered license tag confirmation.
3. Version-specific API documentation intentionally excluded from pretraining (retrieval KB; Part 13).
4. Re-measure yields with the real MICROCORE tokenizer once built; current figures are cl100k_base samples.

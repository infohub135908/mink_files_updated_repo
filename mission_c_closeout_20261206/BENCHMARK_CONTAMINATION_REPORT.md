# Benchmark Contamination Report

**Date:** 2026-12-06
**Manifest:** `BENCHMARK_EXCLUSION_MANIFEST.csv`
**Detector version:** `mink-privacy-scan-3.0.0`
**Status:** `BLOCKED_NO_AUTHORITATIVE_EVAL_MANIFEST`

---

## 1. Headline finding

**No authoritative MINK evaluation / held-out benchmark asset set exists in the
repository or the staging area.** This is a material blocker: exact-match,
normalized-match, reference-solution, near-duplicate and split-decontamination tests
cannot be completed without the evaluation corpus they are supposed to test against.

What was possible — a full-corpus census of benchmark-style markers and a hold list of
strongly evaluation-shaped records — is complete and recorded in the exclusion manifest.

## 2. Evidence for "no authoritative manifest"

Searches performed over `D:\code\mink`:

- Filename search for `swe-bench`, `swebench`, `mmlu`, `gsm8k`, `humaneval`, `evalplus`,
  `mbpp`, `terminal-bench`, `held-out`, `decontam` → **0 matches**.
- Directory search for `eval`, `evals`, `benchmark`, `benchmarks`, `heldout`,
  `held_out`, `decontamination` → 4 `benchmarks/` directories, all containing internal
  performance/quality result files, not evaluation datasets:
  - `mink_architecture_redesign/benchmarks` — `estimate_scale.py`, `pilot.csv`,
    `quality_results.csv`, scaling CSVs.
  - `mink_final_validation/benchmarks` — `local_results.csv`, `comparison_results.csv`,
    `code_retrieval_results.csv`, `pilot_config.json`, `amd_environment.env`.
  - `mink_hybrid_validation/benchmarks` — one benchmark template `.py`.
  - `tokenizer/benchmarks` — tokenizer speed/quality harness data.

None of these is a held-out evaluation set with prompts, gold answers, task IDs, or
patches. There is therefore no manifest to decontaminate against.

## 3. Required contamination tests and their state

| # | Test | State | Reason |
|---|---|---|---|
| 1 | Exact match vs eval items | **NOT RUN** | No eval texts |
| 2 | Normalized match (whitespace/case/unicode) | **NOT RUN** | No eval texts |
| 3 | Task-ID match | **PARTIAL** — heuristic marker census | `instance_id` markers found/held in manifest |
| 4 | Code-patch match | **PARTIAL** — heuristic marker census | `test_patch`/`gold_patch`/`patch` markers |
| 5 | Reference-solution match | **NOT RUN** | No reference solutions |
| 6 | Near-duplicate (MinHash/SimHash) | **NOT RUN** | No eval texts |
| 7 | Train/eval split contamination | **NOT RUN** | No split manifest |

Only tests 3 and 4 could run, and only as marker heuristics, not true matches.

## 4. Full-corpus benchmark-marker census

Every record was scanned for: `swe-bench`, `swebench`, `multi-swe-bench`,
`terminal-bench`, `humaneval`, `human_eval`, `evalplus`, `mbpp`, `mmlu`, `gsm8k`,
`test_patch`, `gold_patch`, `fail_to_pass`, `pass_to_pass`, `instance_id`.

A record is labelled **STRONG_EVAL_RECORD** when it contains either
`fail_to_pass` + `pass_to_pass`, or `instance_id` together with `test_patch`,
`gold_patch` or `patch`. Those records are written to
`BENCHMARK_EXCLUSION_MANIFEST.csv` with action `HOLD_FOR_EVAL_REVIEW`.

Exact record counts are in `PII_SCAN_SUMMARY.json`
(`benchmark_indicator_counts`, `totals.strong_eval_records`). The manifest is the
authoritative row-level list.

## 5. Immutability of the exclusion manifest

- The manifest is generated once from the scan parts and is not edited afterward.
- Its SHA-256 is recorded in `SHA256_MANIFEST.txt`.
- Adding a confirmed eval record only appends to a new version; the original manifest
  and its hash remain for audit.

## 6. Residual contamination risks (explicit)

| Risk | Detail |
|---|---|
| AG-002 | 67,075 records / 16,180,457,603 bytes of agent/SWE-bench-style data; highest exposure to SWE-bench-style eval overlap. |
| AG-005 | Contains an evaluation-shaped split that may include held-out items. |
| Code corpora | CODE-003 / CODE-006 / CODE-015 may overlap public coding benchmarks. |
| Agent corpora | AG-003 / AG-004 / AG-009 may embed task prompts and gold patches. |
| Marker heuristics | A record can be contaminated without containing any marker string. |

Marker heuristics reduce risk; they cannot prove decontamination.

## 7. What a human must supply (A-07)

1. The authoritative MINK evaluation/held-out asset set (prompts, gold answers, task IDs,
   patches, split assignment), or an explicit statement that none exists and that a
   proxy policy is approved.
2. Approval of the `HOLD_FOR_EVAL_REVIEW` treatment for strong eval-marker records.
3. Authorisation to run exact/normalized/near-duplicate/split tests once assets exist.

Until then benchmark status is **OPEN** and the corpus is not training-ready.

## 8. Verdict

**Benchmark contamination cannot be certified. No authoritative eval manifest exists;
only heuristic marker screening and a strong-record hold list were possible. This is a
material blocker for training readiness.**

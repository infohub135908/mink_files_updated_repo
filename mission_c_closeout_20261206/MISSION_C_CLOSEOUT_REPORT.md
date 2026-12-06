# Mission C — Final Closeout Report

**Date:** 2026-12-06
**Workspace:** `D:\mink_research\mission_c_final_closeout_20261206\`
**Verdict:** **`MISSION C TECHNICAL CLOSEOUT COMPLETE — EXPLICIT APPROVALS/BLOCKERS REMAIN`**
**Training readiness:** **NOT READY** (corpus not approved)

---

## 1. Executive summary

All 130 source candidates have an evidence-backed disposition. The recovered corpus is
content-verified and internally reconciled, but it is **not** an approved training
corpus. No dataset is marked accepted, no production tokenizer exists, and no token
count was measured. Every remaining gate is an explicit human approval or a material
blocker, not a hidden or inferred pass.

| Headline | Value |
|---|---|
| Source candidates reconciled | **130** (100 source families) |
| Accepted for training | **0** |
| Excluded | **46** |
| Unresolved (held, not accepted) | **84** |
| Datasets acquired | **42** (41 non-empty + 1 unsupported) |
| Unique retained records | **6,973,883** |
| Unique retained UTF-8 bytes | **44,592,208,994** |
| Production tokenizer | **NONE** (`PHASE_G_PARTIAL`) |
| MINK tokens | **NOT_MEASURED** |
| Human approvals open | **10** (A-01 … A-10) |

The exact reconciliation is `130 = 0 + 46 + 84`.

## 2. Repository provenance and non-destruction

| Item | Value |
|---|---|
| Repo root | `D:\code\mink` |
| Branch | `main` |
| HEAD | `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` |
| Upstream | `origin/main`, **ahead 12, behind 12** |
| Working tree | **dirty, preserved** — 119 porcelain lines (20 untracked, 99 tracked changes) |
| Last commit | `2026-12-01 05:41:37 +0400 Fix weighted heap, dedup_ratio, semantics wording; final remediation` |

No destructive Git action was taken. No commit or push was made. All pre-existing user
changes were left untouched. All new work lives under
`D:\mink_research\mission_c_final_closeout_20261206\` and none of it modifies the
repository.

**Not re-downloaded:** the 42 datasets. **Not re-run:** global deduplication.
**Not modified:** raw data, promoted clean outputs, recovery snapshot, production SQLite
databases, checkpoints, original reports, tokenizer source tree, GQA implementation,
Problem 3 results, verified manifests, or the original final corpus CSV.

## 3. Candidate reconciliation (130 → statuses)

Canonical status counts (sum = 130):

| Status | Count |
|---|---:|
| `LEGAL_REVIEW_REQUIRED` | 41 |
| `INSUFFICIENT_EVIDENCE` | 42 |
| `EXCLUDE` | 22 |
| `INACCESSIBLE_OR_UNAVAILABLE` | 20 |
| `DUPLICATE_SOURCE` | 4 |
| `UNSUPPORTED_FORMAT` | 1 |
| **Total** | **130** |

The 42 acquired datasets are **not** the same thing as the 130 candidates. 88 candidates
were never acquired and are held. The 84 previously "unresolved" candidates are now
resolved into explicit holds/legal-review/exclusions — none was converted to accepted
without evidence. Source-level, dataset-level, record-level and final-training-acceptance
dispositions are kept distinct in
`CANDIDATE_DISPOSITION_RECONCILIATION.csv` and `LICENSING_EVIDENCE_MATRIX.csv`.

## 4. Recovery and content verification

| Stage | Value |
|---|---:|
| Raw records inspected | 8,292,432 |
| Quality-filtered records | 8,154,098 |
| Globally unique retained records | 6,973,883 |
| Unique retained UTF-8 bytes | 44,592,208,994 |
| Records secret-redacted upstream | 2,809 |

- 42 / 42 clean outputs: 0 gzip failures, 0 CRC failures, 0 metric failures.
- 31 / 31 valid legacy baselines `MATCH`; 5 `NO_VALID_BASELINE`; 0 `DIFF`.
- Content audit: exact 6,973,883 records / 44,592,208,994 bytes; 0 SHA mismatch,
  0 malformed, 0 empty, 0 within-output duplicate.
- Immutability: 42 / 42 raw datasets unchanged; snapshot 49 files / 9,596,399,609 bytes;
  production SQLite trio hash-matches the snapshot.
- Promotion: 42 / 42 copied and SHA-256 verified; production `clean` = 42 files /
  10,133,520,524 compressed bytes.

**Distinction preserved:** the 42 phase-F statistics are **41 non-empty text corpora +
1 unsupported zero-row dataset** (`MINK-SCI-010`). The 130 candidates are a different
count.

**Measurement distinction preserved:** Phase B/C `21.254 GB` and Phase D `21.800 GB` are
distinct documented measurements and were not forced to be equal.

## 5. Licensing evidence

`LICENSING_EVIDENCE_MATRIX.csv` — 130 records, 42 acquired.

- 37 acquired sources have hashed local licence evidence; 88 are remote-claim only.
- **41** acquired sources require a human legal decision (`HUMAN_APPROVAL_REQUIRED`).
- Acquired preliminary decisions: **38** acceptable, **3** filtering required,
  **1** licence-acceptable but format-unsupported.
- All-130 preliminary decisions: 84 acceptable, 12 acceptable-with-obligations,
  9 filtering-required, 16 not-acceptable-without-new-evidence, 5 not-acceptable,
  3 no-data, 1 format-unsupported.
- No candidate is marked `APPROVED`. `PRELIMINARY_ACCEPTABLE` is not legal sign-off;
  public availability was never treated as permission.

### 5.1 Mixed-licence sources and filters

| Source | Finding | Action | Retained |
|---|---|---|---:|
| `MINK-LOCAL-001` | raw tree contains `git/commit.c` under GPL-2.0-only | component filter excludes GPL; leak test PASS | 8 records |
| `MINK-LOW-006` | per-row SPDX: 4,249 MIT / 208 Apache-2.0 / 120 BSD-3-Clause / 55 GPL-3.0 | explicit allowlist; 55 GPL rows excluded (245,800 B); leak test PASS | 4,517 rows |
| `MINK-SCI-021` | repo MIT **"except where otherwise stated"**; 20 files embed NEC **noncommercial research-only** terms | exclude 20 noncommercial files (330,274 B) + licence text + 1 unmapped; leak test PASS | 212 records |

The SCI-021 finding is material: repository-level MIT does **not** cover every file. The
20 NEC records must never enter training. This corrects the earlier registry assumption.

SCI-021's MIT notice is preserved byte-for-byte
(`staging/SCI-021_notice_pack/PDEBench-LICENSE.txt`, SHA-256 `53015b22…`), with an
attribution file (`ATTRIBUTION.md`, SHA-256 `d5e2dd0f…`). Both are referenced by the
corpus manifest and README so the obligation survives packaging.

## 6. Privacy

`PII_PRIVACY_POLICY.md`, `PII_SCAN_SUMMARY.json`, `PII_REDACTION_MANIFEST.csv`.

Two-tier, resource-bounded, documented coverage:

| Tier | Scope | Result |
|---|---|---|
| Full secret/credential census | **every record** (6,973,883) | keyword census complete |
| Full benchmark-marker census | **every record** | complete |
| Layered contextual PII classification | deterministic 5.0645% sample (353,193 records) + first 100/dataset | 31,131 flagged |

Contextual sample classes: 21,239 probable personal, 8,713 public-organizational
contact, 2,558 ambiguous, 1,821 false positive, 1,184 synthetic/example,
71 confirmed payment data, 17 confirmed secret.

Sampled actions: **22,732 quarantine**, 8,399 retain-pending-justification. No sensitive
value is stored — only record hash, rule id, class, action, detector version.

Full-corpus heuristic hints (not confirmations): 597,956 email-like, 74,754 IPv4-like,
181,313 phone-like, 352 SSN-like.

Detector regression: 23 synthetic fixtures, **23/23 pass**, including placeholder,
reserved-range, test-card, test-SSN and code-context cases.

Privacy is **OPEN** pending human approval of the policy and borderline categories (A-06).

## 7. Benchmark contamination

`BENCHMARK_CONTAMINATION_REPORT.md`, `BENCHMARK_EXCLUSION_MANIFEST.csv`.

**Material blocker:** no authoritative MINK evaluation/held-out asset set exists in the
repository or staging area (filename and directory searches found only internal
performance/quality benchmarks). Exact, normalized, reference-solution, near-duplicate
and split tests therefore cannot be completed.

What ran: a full-corpus marker census. 9,719 records mention benchmark markers; **7,257**
are strongly evaluation-shaped (`fail_to_pass`+`pass_to_pass`, or `instance_id`+patch) and
are held with action `HOLD_FOR_EVAL_REVIEW`. Hotspots: AG-004 (6,652), AG-002 (449),
CODE-006 (52), AG-003 (55).

Residual contamination risks remain (AG-002 SWE-rebench, AG-005 eval split, code corpora).
Benchmark status is **OPEN** (A-07).

## 8. SCI-010 — real final disposition

`SCI_010_FINAL_DISPOSITION.md`.

**Decision:** `EXCLUDE_UNSUPPORTED_BIOLOGICAL_SEQUENCE` (canonical `UNSUPPORTED_FORMAT`).
The dataset is raw 16S rRNA FASTA + taxonomy TSV (346,671 sequences) with no prose, code,
or computational reasoning. It produced 0 rows and 0 bytes. It was **not** ingested to
make it non-empty, and no FASTA parser was built. The generic finalizer label
`PENDING_TOKENIZATION` is superseded in this closeout. Source file hashes are recorded in
`audit/sci_010_source_hashes.json`. Records/bytes/tokens contributed: **0 / 0 / 0**.

## 9. Tokenizer — `PHASE_G_PARTIAL`, not finalized

`TOKENIZER_FINALIZATION_REPORT.md`, `TOKENIZER_CANDIDATE_COMPARISON.csv`,
`MINK_TOKENIZER_MANIFEST.json`.

- Implementation contract verified on the synthetic v512 artifact: **34/34 pass**
  (PAD=0/BOS=1/EOS=2, byte IDs 3–258, byte-exact round-trip incl. invalid UTF-8,
  determinism, serialization, literal-special safety, no implicit EOS).
- Real measured B.3 points (reused, not retrained): byte-BPE at 8,192 → 3.3592 B/token,
  43.6% merge utilisation; at 16,384 → 3.6362 B/token, 26.4% utilisation.
- The required grid (byte-BPE and byte-unigram at 8,192 / 16,384 / 24,576 / 32,768 /
  48,000) is **not** fully run: only the two real BPE points exist. All other points are
  `NOT_RUN_ELIGIBLE_CORPUS_ABSENT`.
- No production tokenizer was trained because no approved, privacy-cleared,
  benchmark-cleared eligible corpus exists. Training on uncleared data would violate the
  gates; substituting a synthetic/sample tokenizer is forbidden.

## 10. Token accounting — `NOT_MEASURED`

`MINK_TOKEN_ACCOUNTING.json` / `.csv` (43 rows: 42 datasets + SCI-010).

Every dataset has `mink_tokens = null` and `token_status = NOT_MEASURED`. The forbidden
substitutes (`cl100k_base`, GPT-Nano, synthetic v512, byte-length-as-token-proxy,
estimated ratios) were not used. The finalizer's `final_accepted_mink_tokens = 0` is
correct and was not replaced with an estimate.

## 11. Model ⇄ tokenizer contract

`MODEL_TOKENIZER_CONTRACT_REPORT.md`.

Verified from source: output reuses `embedding.weight` (tied), and
`expected_parameter_count` matches the instantiated tiny model exactly
(**28,384 = 28,384**). Target model total = `264,315,904 + 1,024·V`:

| Vocab | Total params |
|---:|---:|
| 8,192 | 272,704,512 |
| 16,384 | 281,093,120 |
| 24,576 | 289,481,728 |
| 32,768 | 297,870,336 |
| 48,000 | 313,467,904 |

**Contract violation persists:** model declares vocab 48,000; every stored tokenizer
artifact is vocab 512 (synthetic). Integration is blocked until a production tokenizer is
trained and frozen.

## 12. Finalizer and independent validation

- Isolated finalizer (`scripts/phase_jk_finalize_isolated.py`, only `OUT_DIR` changed)
  reproduced the original run: **6/6 outputs byte-identical**.
- Result unchanged: `130 = 0 accepted + 46 excluded + 84 unresolved`; phase-F 42;
  44,592,208,994 bytes.
- Final corpus CSV stays **header-only** (0 accepted rows).
- Independent validator: **0 errors**, all gates and mathematical reconciliations pass.
- No original deliverable was overwritten.

## 13. Deliverables

All 26 named deliverables exist at the workspace root, plus a SHA-256 manifest
(`SHA256_MANIFEST.txt`) covering deliverables, staged filters, notice pack, isolated
finalizer outputs, tokenizer artifacts and key audit JSONs.

## 14. What remains open (explicit)

| ID | Approval / blocker | Owner |
|---|---|---|
| A-01 | Permissive-source policy for 38 acquired sources | Legal / data-licensing |
| A-02 | LOCAL-001 GPL component filter | Open-source counsel |
| A-03 | LOW-006 per-row SPDX allowlist | Open-source counsel |
| A-04 | SCI-021 mixed-licence filter + notice pack | Open-source counsel |
| A-05 | SCI-010 permanent exclusion | Project data owner |
| A-06 | Privacy policy + borderline categories | Privacy owner |
| A-07 | Authoritative eval manifest + decontamination | Benchmark owner |
| A-08 | Production tokenizer algorithm + vocabulary | Tokenizer lead + model owner |
| A-09 | Residual technical risks (sampled scans, sampled extraction equivalence, 88 held sources) | Technical owner |
| A-10 | Final corpus acceptance | Project owner |

Additional material blockers: no authoritative eval manifest; no approved eligible corpus;
no production tokenizer at vocab 48,000; privacy contextual coverage is a 5% sample; the
non-GEN extraction equivalence was sampled, not replay-proven.

## 15. Verdict

**`MISSION C TECHNICAL CLOSEOUT COMPLETE — EXPLICIT APPROVALS/BLOCKERS REMAIN`.**

The corpus is content-verified, reconciled and honestly accounted in UTF-8 bytes. It is
**not approved for training**, and no claim of training readiness is made. Closing the ten
approvals above and supplying the missing evaluation assets are the only path to
`MISSION C CLOSED — CORPUS APPROVED FOR TRAINING`.

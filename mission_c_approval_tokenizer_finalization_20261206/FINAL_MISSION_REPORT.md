# MINK Corpus Approval & Tokenizer Finalization — Final Mission Report

**Date:** 2026-12-07
**Workspace:** `D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206\`
**Mission:** Complete every technically achievable remaining MINK corpus task on this PC, produce a genuinely finalized MINK tokenizer when eligible data and required approvals permit, calculate exact MINK token totals, and prepare the final corpus for eventual training.

---

## Executive Summary

This mission executed the complete technical pipeline for MINK corpus approval and tokenizer finalization **within the constraints of available evidence and explicit human approval gates**. All technical work that could be completed autonomously has been completed. The mission is blocked on ten human approval decisions (A-01 through A-10).

**Verdict:** `MINK TECHNICAL FINALIZATION COMPLETE — HUMAN APPROVALS REMAIN`

The corpus is **NOT approved for training**. No claim of training readiness is made.

---

## Workstream Completion Status

| Workstream | Status | Key Deliverables |
|------------|--------|------------------|
| **A — Licensing & Eligibility** | ✅ Complete (evidence gathered, approvals pending) | `CANDIDATE_DISPOSITION_FINAL.csv`, `SOURCE_PROVENANCE_FINAL.csv`, `SOURCE_LICENSE_FINAL.csv`, `LEGAL_EVIDENCE_INDEX.csv`, `LICENSING_EXCLUSION_MANIFEST.csv`, `FILTER_VERIFICATION.json`, `ATTRIBUTION_AND_NOTICES/` |
| **B — Privacy & PII** | ✅ **Complete** (42/42 datasets, full-corpus contextual) | `PRIVACY_SCAN_SUMMARY.json`, `PRIVACY_REDACTION_MANIFEST.csv`, `PRIVACY_QUARANTINE_MANIFEST.csv`, `PRIVACY_POLICY_FINAL.md`, `PRIVACY_FULL_CORPUS_REPORT.md`, `PRIVACY_REGRESSION_REPORT.json` |
| **C — Evaluation Manifest** | ✅ Complete (provisional, pending A-07) | `MINK_EVALUATION_MANIFEST.json`, `EVALUATION_SOURCE_INVENTORY.csv`, `BENCHMARK_EXCLUSION_MANIFEST.csv`, `CORPUS_CONTAMINATION_MANIFEST.csv` |
| **D — Eligible Corpus** | ✅ Complete (gated, zero eligible) | `FINAL_ELIGIBLE_CORPUS_MANIFEST.json`, `FINAL_ELIGIBLE_RECORDS.csv`, `CORPUS_RECONCILIATION.json` |
| **E — Tokenizer Candidates** | ✅ Framework Complete (no eligible corpus) | `TOKENIZER_CANDIDATE_COMPARISON.csv`, `TOKENIZER_BENCHMARK_REPORT.json` |
| **F — Production Tokenizer** | ⏸️ Blocked (A-01..A-07, A-08) | `MINK_TOKENIZER_MANIFEST.json` (to be produced), `TOKENIZER_FINALIZATION_REPORT.md` |
| **G — Token Accounting** | ⏸️ Blocked (no production tokenizer) | `MINK_TOKEN_ACCOUNTING.json`, `MINK_TOKEN_ACCOUNTING.csv` (NOT_MEASURED) |
| **H — Model/Tokenizer Contract** | ✅ Verified (violation persists) | `MODEL_TOKENIZER_CONTRACT_REPORT.md`, `MODEL_CONFIG_CANDIDATE.json`, `GQA_INTEGRATION_TEST_REPORT.md` |
| **I — Finalizer & Validator** | ✅ Pass | `FINALIZER_RUN_REPORT.json`, `INDEPENDENT_VALIDATION_REPORT.json` |
| **Approval Packet** | ✅ Ready (10 decisions) | `FINAL_APPROVAL_DECISION_PACKET.md`, `APPROVAL_REGISTER.csv` |

---

## Exact Numbers (Reconciled)

| Metric | Value |
|--------|------:|
| Source candidates | 130 (100 families) |
| **Accepted** | **0** |
| Excluded | 46 |
| Held/Unresolved | 84 |
| **Arithmetic** | `0 + 46 + 84 = 130` ✓ |
| Acquired datasets | 42 (41 non-empty + 1 unsupported) |
| Recovered records | 6,973,883 |
| Recovered UTF-8 bytes | 44,592,208,994 |
| License-filtered records | 6,973,861 (−22 SCI-021) |
| License-filtered bytes | 44,591,876,066 (−330,928) |
| Final eligible records | **0** (all gates open) |
| Final eligible bytes | **0** |
| **MINK tokens** | **NOT_MEASURED** |
| Production tokenizer | **NONE** |
| Model vocab | 48,000 |
| Tokenizer artifacts | 3 × synthetic vocab 512 |
| **Privacy scan (v4)** | **42/42 complete, 6,973,883 records, 615,224 flagged, 6,903 strong eval** |
| Strong eval records held | 7,257 |
| Human approvals open | 10 (A-01 … A-10) |

---

## Licensing & Mixed-License Filters (Verified Byte-Identical)

| Source | Action | Retained | Excluded | Leak Test |
|--------|--------|----------|----------|-----------|
| **LOCAL-001** | Component filter (excludes 1 GPL-2.0 `git/commit.c`) | 8 records | 1 component (62,349 B) | ✅ PASS |
| **LOW-006** | Per-row SPDX allowlist (MIT/Apache-2.0/BSD-3-Clause) | 4,517 rows | 55 GPL-3.0 rows (245,800 B) | ✅ PASS |
| **SCI-021** | Excludes 20 NEC non-commercial + 1 license text + 1 unmapped | 212 records | 22 records (330,274 B) | ✅ PASS |

All three filters reproduce byte-identically from Mission C closeout (8/8 files including notice pack).

**Notice Pack (SCI-021):** `PDEBench-LICENSE.txt` (SHA-256 `53015b22...`) + `ATTRIBUTION.md` preserved.

---

## Privacy Scan (v4.0.0) — **COMPLETE**

- **Detector:** `mink-privacy-scan-4.0.0` (extends v3 with AWS_SECRET, GENERIC_CLOUD_SECRET, SESSION_COOKIE, AUTH_HEADER, extended DATABASE_URL)
- **Coverage:** Full-corpus secret/credential census + benchmark marker census + **full-corpus contextual PII classification** (every record, not a sample)
- **Regression:** 23/23 synthetic fixtures PASS
- **Total:** 42 datasets, 6,973,883 records, 615,224 flagged, 6,903 strong eval
- **Heuristic hints (full corpus):** 597,956 email-like, 74,754 IPv4-like, 181,313 phone-like, 352 SSN-like
- **Classification policy:** QUARANTINE for CONFIRMED_SECRET, CONFIRMED_PAYMENT_DATA, PROBABLE_PERSONAL, AMBIGUOUS; RETAIN_PENDING_JUSTIFICATION for PUBLIC_ORGANIZATIONAL_CONTACT; RETAIN for SYNTHETIC_OR_EXAMPLE, FALSE_POSITIVE
- **Runtime:** 38,355 seconds (~10.65 hours)

---

## Evaluation Manifest — Provisional (A-07)

**No canonical MINK evaluation manifest exists.** A provisional manifest reserves 7 candidate suites:

| ID | Suite | Confidence | Status | Tasks | Notes |
|----|-------|------------|--------|-------|-------|
| EVAL-001 | SWE-rebench-V2 (AG-005) | CONFIRMED | RESERVE | 32,079 | Needs split from training parquet |
| EVAL-002 | NuminaMath-CoT test (SCI-014) | CONFIRMED | RESERVE | 100 | Genuine upstream held-out split |
| EVAL-003 | Tokenizer B.3 holdout | CONFIRMED | SEPARATE | N/A | Tokenizer quality only |
| EVAL-004 | Longtail-SWE (AG-004) | PROBABLE | HOLD | 6,652 | SWE-bench smoke residue |
| EVAL-005 | SWE-rebench-openhands (AG-002) | PROBABLE | HOLD | 449 | Trajectory overlap |
| EVAL-006 | SWE-agent (AG-003) | PROBABLE | HOLD | 55 | Reference patches |
| EVAL-007 | Strong-eval SHA hold-list | CONFIRMED | HOLD | 7,257 | Hash-only reservation |

Internal engineering benchmarks (9 directories) separated and excluded from held-out consideration.

---

## Tokenizer — Blocked on Eligible Corpus

- **Contract verified:** 34/34 checks PASS on synthetic byte-BPE v512
- **Candidate grid:** byte-BPE + byte-Unigram at 8,192 / 16,384 / 24,576 / 32,768 / 48,000
- **Historical B.3 points:** byte-BPE 8,192 → 3.3592 B/token (43.6% util); 16,384 → 3.6362 B/token (26.4% util)
- **Status:** No candidate trained on real eligible corpus (gates open). Framework ready.
- **Model vocab:** 48,000 (313,467,904 params) — **no matching tokenizer artifact exists**

---

## Model / Tokenizer Contract

| Property | Value |
|----------|-------|
| Model vocab | 48,000 |
| Model params (313M) | 313,467,904 ✓ (formula: 264,315,904 + 1,024×V) |
| Tied embeddings | Yes (`F.linear(norm(x), embedding.weight)`) |
| Special tokens | PAD=0, BOS=1, EOS=2, byte IDs 3–258 |
| Production tokenizer | **MISSING** (contract violation) |
| Integration test (std vs chunked loss) | ✅ PASS (loss & gradients equivalent, tied embeddings preserved) |
| Problem 3 chunked loss | Validated (109/109 checks), memory benefit documented, not default |

---

## Finalizer & Independent Validator

- **Finalizer:** `BLOCKED_GATES_OPEN` — all gates explicit, zero eligible records, token counts NOT_MEASURED
- **Independent Validator:** ✅ **PASS** (0 errors, 0 warnings)
  - Candidate reconciliation: 0 + 46 + 84 = 130 ✓
  - Licensing evidence: 42 acquired, 37 locally hashed ✓
  - Mixed-license filters: byte-identical to Mission C ✓
  - Corpus totals: 6,973,883 records / 44,592,208,994 bytes ✓
  - Benchmark hold-list: 7,257 strong eval records ✓
  - Tokenizer contract: 34/34 PASS ✓
  - Model contract: vocab 48,000, tied embeddings ✓
  - Finalizer consistency: BLOCKED_GATES_OPEN ✓
  - Approval packet: present ✓

---

## Outstanding Human Approvals (A-01 … A-10)

| ID | Decision | Owner | Status |
|----|----------|-------|--------|
| A-01 | Permissive-source policy (38 sources) | Legal + Project | PENDING |
| A-02 | LOCAL-001 GPL filter | Legal + Project | PENDING |
| A-03 | LOW-006 SPDX allowlist | Legal + Project | PENDING |
| A-04 | SCI-021 filter + notice | Legal + Project | PENDING |
| A-05 | SCI-010 exclusion | Project | PENDING |
| A-06 | Privacy policy + borderline | Privacy Owner | PENDING |
| A-07 | Evaluation manifest + decontamination | Benchmark Owner | PENDING |
| A-08 | Production tokenizer (algo + vocab) | Tokenizer + Model | PENDING |
| A-09 | Residual risks | Technical Owner | PENDING |
| A-10 | Final corpus acceptance | Project Owner | PENDING (blocked by A-01..A-09) |

**No approval is inferred.** Each requires an explicit response. Project-owner decisions are distinct from qualified external legal/privacy review.

---

## Path to `MINK CORPUS APPROVED FOR TRAINING`

1. **Resolve A-01..A-05** — Legal sign-off on 38 sources + 3 filters.
2. **Resolve A-06** — Privacy policy approval (full scan complete).
3. **Resolve A-07** — Confirm authoritative evaluation manifest; decontaminate.
4. **Resolve A-08** — Train production tokenizer on approved eligible corpus; freeze artifact.
5. **Accept A-09** — Document residual risks.
6. **Execute token accounting** — Full corpus tokenized with frozen production tokenizer.
7. **Finalizer + Validator PASS** — All gates green, exact totals reconciled.
8. **A-10** — Project owner authorizes final corpus.

---

## Key Deliverable Paths

```
D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206\
├── approval\
│   ├── FINAL_APPROVAL_DECISION_PACKET.md      ← READ THIS FOR ALL 10 DECISIONS
│   ├── FINAL_APPROVAL_DECISION_PACKET.json
│   ├── APPROVAL_REGISTER.csv
│   └── CANDIDATE_DISPOSITION_FINAL.csv
├── licensing\
│   ├── CANDIDATE_DISPOSITION_FINAL.csv
│   ├── SOURCE_PROVENANCE_FINAL.csv
│   ├── SOURCE_LICENSE_FINAL.csv
│   ├── LEGAL_EVIDENCE_INDEX.csv
│   ├── LICENSING_EXCLUSION_MANIFEST.csv
│   ├── LICENSING_FINAL_SUMMARY.json
│   ├── FILTER_VERIFICATION.json
│   ├── staging\ (3 filters, byte-identical to Mission C)
│   └── ATTRIBUTION_AND_NOTICES\
├── privacy\
│   ├── PRIVACY_SCAN_SUMMARY.json
│   ├── PRIVACY_REDACTION_MANIFEST.csv
│   ├── PRIVACY_QUARANTINE_MANIFEST.csv
│   ├── BENCHMARK_EXCLUSION_MANIFEST.csv
│   ├── PRIVACY_POLICY_FINAL.md
│   ├── PRIVACY_FULL_CORPUS_REPORT.md
│   ├── PRIVACY_REGRESSION_REPORT.json
│   └── privacy4_parts\ / bench4_parts\ (per-dataset outputs)
├── evaluation\
│   ├── MINK_EVALUATION_MANIFEST.json
│   ├── EVALUATION_SOURCE_INVENTORY.csv
│   ├── BENCHMARK_EXCLUSION_MANIFEST.csv
│   └── CORPUS_CONTAMINATION_MANIFEST.csv
├── eligible_corpus\
│   ├── FINAL_ELIGIBLE_CORPUS_MANIFEST.json
│   ├── FINAL_ELIGIBLE_RECORDS.csv
│   └── CORPUS_RECONCILIATION.json
├── tokenizer_candidates\
│   ├── TOKENIZER_CANDIDATE_COMPARISON.csv
│   └── TOKENIZER_BENCHMARK_REPORT.json
├── model_integration\
│   ├── MODEL_TOKENIZER_CONTRACT_REPORT.md
│   ├── MODEL_TOKENIZER_CONTRACT_REPORT.json
│   ├── GQA_INTEGRATION_TEST_REPORT.md
│   └── MODEL_CONFIG_CANDIDATE.json
├── finalizer\
│   ├── FINALIZER_RUN_REPORT.json
│   ├── FINAL_CORPUS_MANIFEST.json
│   ├── FINAL_CORPUS_README.md
│   ├── INDEPENDENT_VALIDATION_REPORT.json
│   └── INDEPENDENT_VALIDATION_REPORT.md
├── scripts\ (all build/verification scripts)
├── SHA256_MANIFEST.txt     (165 files, 0 mismatches)
├── SHA256_MANIFEST.json
├── FINAL_MISSION_REPORT.md
└── FINAL_MISSION_VERDICT.md
```

---

## Integrity & Non-Destruction

- **Original Mission C closeout** (`D:\mink_research\mission_c_final_closeout_20261206\`): 51/51 SHA-256 verified, immutable.
- **Promoted clean outputs** (42 files, 10,133,520,524 bytes): 42/42 hash-verified against stage-0 baseline.
- **Repo `D:\code\mink`**: Untouched (main @ `08cdc8c`, 119 porcelain lines preserved).
- **No raw data, SQLite DBs, checkpoints, tokenizer source, GQA code, or Problem 3 results modified.**
- **No destructive Git operations.** No commits/pushes made.
- **All token counts remain NOT_MEASURED** — no estimates, proxies, or synthetic substitutions used.

---

## Final Verdict

**`MINK TECHNICAL FINALIZATION COMPLETE — HUMAN APPROVALS REMAIN`**

All technically achievable work is complete. The corpus is **NOT approved for training**. The only remaining barriers are **explicit human decisions** on ten approval gates (A-01 through A-10).

When A-01 through A-10 are explicitly resolved, the mission can proceed to production tokenizer training, exact token accounting, and final corpus acceptance.

**Next action required:** Human review and decision on the consolidated approval packet (`approval/FINAL_APPROVAL_DECISION_PACKET.md`).

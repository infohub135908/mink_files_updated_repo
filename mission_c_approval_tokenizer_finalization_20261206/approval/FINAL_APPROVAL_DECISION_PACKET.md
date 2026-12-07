# MINK Final Approval Decision Packet

**Mission:** MINK CORPUS APPROVAL AND TOKENIZER FINALIZATION
**Date:** 2026-12-06
**Status:** ALL TEN APPROVALS PENDING

---

## A-01: Permissive-source policy for 38 acquired sources

**Decision Type:** PROJECT_OWNER_WITH_LEGAL_COUNSEL

### Evidence

- LICENSING_EVIDENCE_MATRIX.csv: 42 acquired, 41 require sign-off
- licensing_evidence_matrix.json summary: 84 PRELIMINARY_ACCEPTABLE, 12 PRELIMINARY_ACCEPTABLE_WITH_OBLIGATIONS, 9 FILTERING_REQUIRED
- Local evidence hashed: 37 sources with file-level SHA-256; 88 remote-claim-only
- Licenses in acquired set: MIT (18), Apache-2.0 (9), CC-BY-4.0 (7), CC0 (3), BSD-3-Clause (2), multi-expression (3)

### Recommendation

Approve the permissive-source policy: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, CC0, CC-BY-4.0, ODC-BY where license coverage is verified at file/dataset level. Hold GPL/copyleft, non-commercial, share-alike, and ambiguous for separate legal review.

### Alternatives

- More restrictive: approve only CC0 + Public Domain (excludes ~35 sources).
- More permissive: accept all preliminary acceptable without file-level verification (legal risk).

### Impact if Approved

38 sources (41 non-empty datasets minus 3 filtered) can proceed to privacy/benchmark gates. 0 accepted yet.

### Impact if Rejected

All 41 acquired sources remain blocked; corpus stays at 0 accepted.

### Blocked If Pending

A-02, A-03, A-04, A-06, A-07, A-08, A-10

**Requires External Review:** True

**Project Owner Can Decide:** True

**Legal Review Required:** True

---

## A-02: LOCAL-001 GPL component filter

**Decision Type:** PROJECT_OWNER_WITH_LEGAL_COUNSEL

### Evidence

- Component manifest: 15 source files + manifest; 1 GPL-2.0-only (git/commit.c, 62,349 B)
- Promoted clean: 8 permissive records only (PSF-2.0, BSD-3-Clause, MIT, Apache-2.0)
- Filter leak test: PASS (0 GPL bytes in filtered output)
- Filtered SHA-256: b839e86db6e4423e9c2c4b2fdf840b854a341c33ac21e11de761dd1dacf56a18
- Component manifest SHA-256: 75f0b0cef420931ee71fbb7282c9949df2d68f1a4a024c50e605b4edbea6054e

### Recommendation

Approve the component filter: exclude the GPL-2.0 component, retain 8 permissive components. Filter is byte-identical to promoted clean output.

### Alternatives

- Reject filter: exclude entire LOCAL-001 source (loses 8 permissive records).
- Accept GPL component: introduces copyleft obligation (not recommended without full legal review).

### Impact if Approved

LOCAL-001 contributes 8 records / ~1.1 MB to eligible corpus.

### Impact if Rejected

LOCAL-001 excluded entirely (0 records).

### Blocked If Pending

A-10

**Requires External Review:** True

**Project Owner Can Decide:** True

**Legal Review Required:** True

---

## A-03: LOW-006 per-row SPDX allowlist (MIT/Apache-2.0/BSD-3-Clause)

**Decision Type:** PROJECT_OWNER_WITH_LEGAL_COUNSEL

### Evidence

- Raw rows: 4,632 total (4,249 MIT, 208 Apache-2.0, 120 BSD-3-Clause, 55 GPL-3.0)
- Allowlist: MIT, Apache-2.0, BSD-3-Clause → 4,517 rows retained (55 GPL excluded, 245,800 B)
- Quality/dedup dropped: 60 allowed rows
- Leak test: PASS (0 GPL rows in filtered output)
- Filtered SHA-256: e67e86fd0bd0b14e8e98911b86b5aa61fcf6e4b73cb21cc9cb30e87761dc0862
- Manifest SHA-256: 2d8e090b0aa247013f868b24e00561b22f331feabbbe017479e00b68788826e4

### Recommendation

Approve the per-row SPDX allowlist. Excludes 55 GPL-3.0 rows cleanly.

### Alternatives

- Expand allowlist to include GPL-3.0 (copyleft risk; requires separate legal opinion).
- Reject entire LOW-006 (loses 4,517 permissive records).

### Impact if Approved

LOW-006 contributes 4,517 records / ~37 MB to eligible corpus.

### Impact if Rejected

LOW-006 excluded entirely (0 records).

### Blocked If Pending

A-10

**Requires External Review:** True

**Project Owner Can Decide:** True

**Legal Review Required:** True

---

## A-04: SCI-021 mixed-licence filter + notice pack

**Decision Type:** PROJECT_OWNER_WITH_LEGAL_COUNSEL

### Evidence

- 281 zip entries → 234 promoted clean records
- 20 records embed NEC non-commercial research-only terms (330,274 B) → EXCLUDED
- 1 license text file → EXCLUDED (evidence, not training)
- 1 unmapped → QUARANTINED
- 212 records retained under repository MIT default (requires human confirmation)
- Notice pack: PDEBench-LICENSE.txt (SHA-256 53015b22...) + ATTRIBUTION.md preserved
- Leak test: PASS (0 non-commercial bytes in filtered output)
- Filtered SHA-256: 9d19c1092cabe004b037e0d7af23f02574ee96de2c934183263be0d847fd4801

### Recommendation

Approve the SCI-021 filter: exclude 20 non-commercial records + license text + 1 unmapped; retain 212 records under MIT with notice pack. Requires legal confirmation that repository MIT covers retained files.

### Alternatives

- Exclude entire SCI-021 (loses 212 records / ~380 KB).
- Accept non-commercial records (introduces use restriction; not recommended).

### Impact if Approved

SCI-021 contributes 212 records / ~380 KB to eligible corpus with preserved MIT notice.

### Impact if Rejected

SCI-021 excluded entirely.

### Blocked If Pending

A-10

**Requires External Review:** True

**Project Owner Can Decide:** True

**Legal Review Required:** True

---

## A-05: SCI-010 permanent exclusion (unsupported biological sequence)

**Decision Type:** PROJECT_OWNER

### Evidence

- Content: 16S rRNA FASTA (346,671 sequences) + taxonomy TSV
- No prose, code, or computational reasoning content
- Promoted clean: 0 records, 0 bytes
- Canonical disposition: UNSUPPORTED_FORMAT
- Source hashes recorded in audit/sci_010_source_hashes.json
- Records/bytes/tokens contributed: 0 / 0 / 0

### Recommendation

Approve permanent exclusion. No FASTA parser or genomic tokenizer will be built. Revisit only if new evidence shows MINK-relevant computational content.

### Alternatives

- Keep as HELD (no change; already contributes nothing).

### Impact if Approved

SCI-010 formally excluded; no impact on corpus (already 0).

### Impact if Rejected

Remains HELD with no path to acceptance.

### Blocked If Pending

A-10

**Requires External Review:** False

**Project Owner Can Decide:** True

**Legal Review Required:** False

---

## A-06: Privacy policy + borderline categories

**Decision Type:** PRIVACY_OWNER

### Evidence

- Full-corpus secret/credential census: COMPLETE (6,973,883 records)
- Full-corpus benchmark marker census: COMPLETE (9,719 mentions, 7,257 strong)
- Contextual PII classification: FULL CORPUS (in progress, 27/42 datasets done)
- Current v3 sample (5.06%): 31,131 flagged (22,732 quarantine, 8,399 retain-pending)
- Heuristic hints: 597,956 email-like, 74,754 IPv4-like, 181,313 phone-like, 352 SSN-like
- Detector regression: 23/23 PASS (v4 adds 4 new credential patterns)
- Full scan ETA: ~3,000 sec total; 1,258 sec elapsed, 27/42 datasets

### Recommendation

Approve the privacy policy: quarantine CONFIRMED_SECRET and CONFIRMED_PAYMENT_DATA; redact where semantics preserved; quarantine PROBABLE_PERSONAL and AMBIGUOUS; retain PUBLIC_ORGANIZATIONAL_CONTACT with justification; retain SYNTHETIC_OR_EXAMPLE and FALSE_POSITIVE. Full contextual scan must complete before A-10.

### Alternatives

- Stricter: exclude all AMBIGUOUS and PROBABLE_PERSONAL (reduces corpus further).
- Looser: retain PUBLIC_ORGANIZATIONAL_CONTACT without justification (privacy risk).

### Impact if Approved

Full scan completes; final redaction/quarantine manifest produced. Residual risk documented.

### Impact if Rejected

Privacy gate remains open; A-10 blocked.

### Blocked If Pending

A-10

**Requires External Review:** True

**Project Owner Can Decide:** False

**Legal Review Required:** False

---

## A-07: Authoritative MINK evaluation manifest + decontamination policy

**Decision Type:** BENCHMARK_OWNER

### Evidence

- NO canonical MINK evaluation manifest exists (verified across all project roots)
- Provisional manifest built: 7 candidate suites (3 CONFIRMED, 3 PROBABLE, 1 hash-hold-list)
- EVAL-001: SWE-rebench-V2 (AG-005) - 32,079 tasks, gold patches, F2P/P2P, instance_id - NEEDS SPLIT FROM TRAINING FILE
- EVAL-002: NuminaMath-CoT test split (SCI-014) - 100 examples, genuine held-out split
- EVAL-003: Tokenizer B.3 holdout - tokenizer quality ONLY, not LM eval
- EVAL-004: AG-004 Longtail-SWE - 6,652 strong markers (probable)
- EVAL-005: AG-002 SWE-rebench-openhands - 449 strong markers (probable)
- EVAL-006: AG-003 SWE-agent - 55 strong markers (probable)
- EVAL-007: Full-corpus strong-eval SHA hold-list - 7,257 records reserved
- Internal engineering benchmarks identified and separated (9 directories)

### Recommendation

Confirm which suites are intended as held-out MINK evaluations. For each confirmed suite, approve exclusion scope (DATASET_LEVEL / SPLIT_LEVEL / RECORD_LEVEL). Supply any additional eval assets not discovered.

### Alternatives

- Accept all 7 as provisional reservations (decontaminate against all).
- Reject speculative/probable suites; only confirm EVAL-001, EVAL-002.

### Impact if Approved

Decontamination can be certified against confirmed scope. A-10 unblocked pending other gates.

### Impact if Rejected

No decontamination certification possible; A-10 blocked.

### Blocked If Pending

A-10

**Requires External Review:** False

**Project Owner Can Decide:** True

**Legal Review Required:** False

---

## A-08: Production tokenizer algorithm + vocabulary selection

**Decision Type:** TOKENIZER_LEAD_WITH_MODEL_OWNER

### Evidence

- Model declares vocab 48,000 (313M params = 313,467,904); all artifacts are synthetic vocab 512
- Contract violation persists: model vocab ≠ tokenizer vocab
- Candidate grid: byte-BPE + byte-Unigram at 8,192 / 16,384 / 24,576 / 32,768 / 48,000
- Historical B.3 real-corpus points: byte-BPE 8,192 → 3.3592 B/token (43.6% util); 16,384 → 3.6362 B/token (26.4% util)
- Byte-Unigram unmeasured on real corpus; synthetic throughput favored Unigram
- No candidate trained on eligible corpus (gates open)
- Contract checks: 34/34 PASS on synthetic v512 artifact

### Recommendation

After eligible corpus is approved, train both algorithms at all 5 vocab sizes on eligible data. Select based on: compression (B/token), domain coverage (code/math/agent), vocabulary utilization, throughput, and model parameter budget. 48,000 is the model target but smaller vocabs save embedding parameters at cost of sequence length.

### Alternatives

- Default to byte-BPE 48,000 (matches model, unproven on eligible corpus).
- Select smaller vocab (e.g., 32,768) to reduce embedding params; accept longer sequences.
- Select byte-Unigram if it compresses technical domains better on eligible data.

### Impact if Approved

Production tokenizer trained, frozen, artifact versioned. A-10 unblocked pending other gates.

### Impact if Rejected

No production tokenizer; token counts remain NOT_MEASURED; A-10 blocked.

### Blocked If Pending

A-01, A-06, A-07, A-10

**Requires External Review:** False

**Project Owner Can Decide:** True

**Legal Review Required:** False

---

## A-09: Residual technical risks acceptance

**Decision Type:** TECHNICAL_OWNER

### Evidence

- Privacy contextual coverage: full scan in progress (was 5% sample in Mission C)
- Non-GEN extraction equivalence: sampled, not replay-proven
- 88 source candidates never acquired (HELD or INSUFFICIENT_EVIDENCE)
- 41 acquired sources require legal sign-off (A-01)
- Benchmark decontamination: hash-based only; no task/answer/prompt matching possible without canonical eval manifest
- SCI-010 unsupported format exclusion is final unless new evidence
- Tokenizer trained on sample, not full corpus (standard practice, but documented)

### Recommendation

Accept residual risks with documentation: (1) privacy scan completes at full-corpus contextual level before A-10; (2) non-GEN extraction noted as sampled; (3) 88 unacquired sources remain HELD; (4) decontamination limited to hash + marker matching; (5) tokenizer sample representativeness documented.

### Alternatives

- Require full remediation before A-10 (delays indefinitely).
- Accept with mitigations (e.g., post-training privacy audit, extended eval suite).

### Impact if Approved

A-10 can proceed with documented caveats.

### Impact if Rejected

Mission cannot reach CORPUS APPROVED FOR TRAINING without resolving each.

### Blocked If Pending

A-10

**Requires External Review:** False

**Project Owner Can Decide:** True

**Legal Review Required:** False

---

## A-10: Final corpus acceptance

**Decision Type:** PROJECT_OWNER

### Evidence

- Candidate reconciliation: 130 = 0 accepted + 46 excluded + 84 held
- Acquired datasets: 42 (41 non-empty + 1 unsupported)
- Recovered corpus: 6,973,883 records / 44,592,208,994 UTF-8 bytes
- License-filtered: 6,973,861 records / 44,591,876,066 bytes (22 SCI-021 excluded)
- Privacy: full scan in progress (27/42 datasets)
- Benchmark: 7,257 strong-eval records held pending A-07
- Tokenizer: NOT_FINALIZED (vocab 48,000 model vs 512 synthetic)
- Token counts: NOT_MEASURED
- All prior gates (A-01..A-09) must be resolved first

### Recommendation

Do NOT approve final corpus until A-01 through A-09 are explicitly resolved. This gate is the final acceptance; it authorizes the exact corpus for training.

### Alternatives

- Partial acceptance (e.g., accept only fully cleared subset) - requires defining subset.

### Impact if Approved

MINK CORPUS APPROVED FOR TRAINING. Token accounting runs. Model training can begin.

### Impact if Rejected

Corpus remains BLOCKED. Technical closeout complete but no training authorization.

### Blocked If Pending

A-01, A-02, A-03, A-04, A-05, A-06, A-07, A-08, A-09

**Requires External Review:** False

**Project Owner Can Decide:** True

**Legal Review Required:** False

---


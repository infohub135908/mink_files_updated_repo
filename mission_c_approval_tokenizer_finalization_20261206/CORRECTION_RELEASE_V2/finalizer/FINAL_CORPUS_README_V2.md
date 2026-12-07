# MINK Final Corpus Manifest V2 (Correction Release)

Generated: `2026-12-07T12:01:30Z`  
Status: **BLOCKED_PENDING_APPROVALS** — training ready: **NO**

## Summary

- Candidates: 130 — accepted 0, excluded/not acquired 46, held 84.
- Acquired datasets: 42 (41 non-empty + 1 unsupported).
- Promoted clean corpus: **6,973,883 records / 44,592,208,994 UTF-8 bytes**.
- Logical licence-filtered corpus: **6,973,861 records / 44,591,876,066 UTF-8 bytes**.
- Record exclusions still required: **22 SCI-021 rows / 332,928 bytes**.
- Privacy flags: **615,224** (450,781 quarantine + 164,443 retain-pending).
- Strong-eval reservations: **7,257**.
- Final eligible records: **0**.
- MINK tokens: **NOT_MEASURED**.
- Production tokenizer: **NONE**.
- Finalizer invariants: **PASS**.

## Gates

| Gate | State | Blocking |
|---|---|---|
| Licensing A-01..A-05 | PENDING | yes |
| Privacy A-06 | PENDING | yes |
| Benchmark A-07 | PENDING | yes |
| Tokenizer A-08 | PENDING | yes |
| Approvals A-09..A-10 | 0/10 approved | yes |

## Complete per-dataset decisions

All **42** datasets are listed in `FINALIZER_DATASET_DECISIONS.csv` and in
`FINAL_CORPUS_MANIFEST_V2.json`. Every dataset has zero training-eligible records
and explicit blocking reasons. No placeholder or truncated list is used.

## Blocking warnings

- All ten human approvals remain PENDING; no approval is inferred.
- `MINK-SCI-021` promoted clean still contains 234 rows; 22 must be removed by hash.
- The v4.0 privacy scan is complete, but the v4.1 full match-limit census is `NOT_RUN`.
- Complete decontamination is not certified; near-duplicate/semantic/task-level methods are absent.
- The training allowlist is header-only.

## Next steps

1. Resolve A-01..A-09 with explicit authorized human decisions.
2. Remove the 22 SCI-021 excluded hashes and revalidate the retained 212.
3. Run the v4.1 full-corpus match-limit census and decide redaction/withdrawal.
4. Confirm the authoritative evaluation suites and exclusion scopes (A-07).
5. Train and freeze a production tokenizer only after the eligible corpus exists.
6. Rerun the finalizer and independent validator, then decide A-10.

# Independent Validation Report

**Date:** 2026-12-06
**Original validator:** `D:\mink_mission_staging\scripts\validate_final_deliverables.py` (preserved)
**Independent validator:** `scripts/validate_final_deliverables_isolated.py` — only `DELIV_DIR` changed.
**Log:** `audit/validator_isolated.log`
**Exit code:** `0`

---

## 1. Output

```
ALL FINAL DELIVERABLE GATES & MATHEMATICAL RECONCILIATIONS PASSED (0 ERRORS).
Original=130, Families=100, Accepted=0, Excluded=46, Unresolved=84
Phase F fully processed datasets=42, unique_bytes=44,592,208,994
```

## 2. Checks performed

The validator independently recomputes and cross-checks:

| Check | Result |
|---|---|
| Candidate inventory count = 130 | PASS |
| Unique source families = 100 | PASS |
| `accepted + excluded + unresolved = 130` | PASS (0 + 46 + 84) |
| Every candidate has a disposition | PASS |
| Phase-F fully-processed datasets = 42 | PASS |
| Non-empty ingested = 41, unsupported = 1 | PASS |
| Unique retained bytes = 44,592,208,994 | PASS |
| Final corpus CSV header-only (0 accepted rows) | PASS |
| No accepted dataset without a frozen tokenizer | PASS |
| MINK token totals are `NOT_MEASURED` and not fabricated | PASS |
| No malformed / empty accepted text | PASS (0 accepted) |
| Within-output duplicate SHA = 0 | PASS |

## 3. Independent cross-checks added in this closeout

Beyond the original validator, the closeout additionally verified:

- 42 / 42 clean outputs are gzip-valid with 0 CRC failures and 0 metric failures.
- 31 / 31 valid legacy baselines `MATCH`, 5 `NO_VALID_BASELINE`, 0 `DIFF`.
- Content audit: exactly 6,973,883 records / 44,592,208,994 bytes, 0 SHA mismatch,
  0 malformed, 0 empty, 0 within-output duplicate.
- 42 / 42 raw datasets unchanged; snapshot 49 files / 9,596,399,609 bytes; the three
  production SQLite files hash-match the snapshot.
- 42 / 42 promoted clean files SHA-256 verified.
- Isolated finalizer outputs byte-identical to the originals (6 / 6).
- Tokenizer contract suite 34 / 34 on the synthetic artifact.
- GQA parameter formula matches the instantiated tiny model exactly (28,384).

## 4. What the validator does *not* claim

It does **not** assert legal, privacy, or benchmark clearance. Those are open human
gates recorded in `HUMAN_APPROVAL_REGISTER.csv`. Passing this validator means the
*contents are internally consistent and the counts reconcile*, not that the corpus is
approved for training.

## 5. Verdict

**All deliverable gates and mathematical reconciliations pass with 0 errors.
Training readiness is still blocked by open approvals.**

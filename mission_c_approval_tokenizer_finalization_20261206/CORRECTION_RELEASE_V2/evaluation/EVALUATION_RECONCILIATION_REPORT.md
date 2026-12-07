# MINK Evaluation Reconciliation (Correction Release V2)

Generated: `2026-12-07T11:50:54Z`

## Set reconciliation

| Metric | Count |
|---|---:|
| V3 strong-evaluation reservations | 7,257 |
| V4 strong-evaluation records | 6,903 |
| V3 ∩ V4 | 6,903 |
| V3-only historical reservations | 354 |
| V4-only records | 0 |
| Conservative union held | 7,257 |

**Relationship verified:** `V4 ⊆ V3`; `V3 ∪ V4 = 7,257`; `V3-only = 354`.

The 354 v3-only records are retained as historical reservations. They are not
silently released. No v4-only records exist.

## Source evidence

| Manifest | Rows | SHA-256 | Detector |
|---|---:|---|---|
| V3 `CORPUS_CONTAMINATION_MANIFEST.csv` | 7,257 | `510e4079bd10400e8e242ae80bb6b979acc1109182a55ae8336c57aeb0eb3b41` | 3.0.0 |
| V4 `BENCHMARK_EXCLUSION_MANIFEST.csv` | 6,903 | `c48a7f3436b021afa5066f61d8f5cdd11a9ca21f84eef949626d0101f8479e23` | 4.0.0 |
| Union `EVALUATION_RESERVATION_UNION.csv` | 7,257 | `adaf99a08e8fa52c3fb5619d522638bb05859e54989394a984d4b1eb97906d59` | 3.0.0 + 4.0.0 |

## Evaluation scopes

- **EVAL-001 (SWE-rebench-V2, AG-005):** 32,079 parquet tasks verified by row
  count and source hash. Task-level carving is **NOT PERFORMED**; the full source
  dataset stays reserved at dataset level until its split boundary is established.
- **EVAL-002 (NuminaMath-CoT test split):** 100 test rows and source hash verified.
  The test split is reserved at split level. Exact content-overlap testing is
  limited (see reconciliation JSON); no automatic removal of training records.
- **EVAL-003 (Tokenizer B.3):** `TOKENIZER_EVAL_ONLY`; not a language-model benchmark.
- **EVAL-004 (Longtail-SWE, AG-004):** 6,666 parquet rows; 6,652
  conservative strong-eval reservations. Eval-shaped, not confirmed held-out tasks.
- **EVAL-005 (SWE-rebench-openhands, AG-002):** 449
  conservative reservations (449 v3, 177 v4).
- **EVAL-006 (SWE-agent, AG-003):** 55 conservative
  reservations (55 v3, 35 v4); 80,036 parquet rows verified.
- **EVAL-007 (hash hold-list):** conservative 7,257-record union; a reservation
  list, not a standalone task benchmark.

## Decontamination limits

Available and verified: exact SHA-256, record-hash hold-list, benchmark-marker
substring. Not implemented: normalized-text matching, task-ID joins, reference-
solution matching, near-duplicate detection, semantic matching. Complete
decontamination is **not certified**. A-07 remains pending until the benchmark
owner confirms suites and exclusion scopes.

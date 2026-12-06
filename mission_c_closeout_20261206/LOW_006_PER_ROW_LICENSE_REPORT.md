# LOW-006 — Per-Row SPDX License Report

**Source:** `MINK-LOW-006` — NickIBrody/powershell-code-corpus
**Raw rows:** 4,632 (`powershell_dataset.jsonl`)
**Promoted clean records:** 4,517
**Staged output:** `staging/LOW-006.filtered.clean.jsonl.gz`
**Row manifest:** `staging/LOW-006.per_row_license_manifest.csv`
**Leak test:** **PASS** (0 excluded-license hashes in the staged output)
**Legal status:** proposed allowlist prepared; **human approval still required**

---

## 1. Per-row SPDX census

| SPDX value | Rows | UTF-8 bytes | Retained in clean | Action |
|---|---:|---:|---:|---|
| `mit` | 4,249 | 33,986,209 | 4,189 | allowlisted |
| `apache-2.0` | 208 | 1,128,861 | 208 | allowlisted |
| `bsd-3-clause` | 120 | 1,931,066 | 120 | allowlisted |
| `gpl-3.0` | 55 | 245,800 | 0 | **excluded** |
| **Total** | **4,632** | **37,291,936** | **4,517** | |

Two allowlisted rows did not reach the promoted clean output because of the
upstream quality/dedup pass (60 rows total dropped for quality or dedup, of which
2 were allowlisted). Their removal reason is recorded as
`DROPPED_BY_QUALITY_OR_DEDUP`, distinct from a license exclusion.

## 2. Allowlist policy

Proposed explicit allowlist for this source:

```
mit
apache-2.0
bsd-3-clause
```

Denylist observed in this source: `gpl-3.0`. Missing, malformed, or empty SPDX
values would be excluded; none were observed (0 missing, 0 malformed, 0 empty).
License is taken strictly from the per-row `license` field; it is **not** inferred
from repository metadata.

## 3. Byte accounting

| Disposition | Rows | Bytes |
|---|---:|---:|
| Retained (allowlisted, in clean) | 4,517 | 36,116,924 |
| Allowlisted but dropped by quality/dedup | 2 | ~ (included in 60-row total below) |
| Dropped by quality/dedup (all licenses) | 60 | 929,212 |
| Excluded for license (`gpl-3.0`) | 55 | 245,800 |

Exact row-level reasons and original row numbers are in
`staging/LOW-006.per_row_license_manifest.csv`. Each row preserves:
`raw_line`, `repo`, `path`, `spdx_license`, `bytes_utf8`, `sha256`, `action`,
`reason`.

## 4. Verification

| Check | Result |
|---|---|
| Raw rows parsed | 4,632 |
| Malformed JSON rows | 0 |
| Rows with empty SPDX | 0 |
| Distinct SPDX values | 4 |
| Excluded license rows | 55 |
| GPL hashes present in staged output | 0 |
| Staged retained records | 4,517 |
| Staged gzip SHA-256 | `e67e86fd0bd0b14e8e98911b86b5aa61fcf6e4b73cb21cc9cb30e87761dc0862` |
| Row manifest SHA-256 | `2d8e090b0aa247013f868b24e00561b22f331feabbbe017479e00b68788826e4` |
| Deterministic re-run | identical hashes |

## 5. Residual legal question for human decision

> **Q-L2:** May the project adopt the three-license allowlist above for this
> source, treating `gpl-3.0` rows as excluded?

Recommended treatment: accept after filtering, conditioned on the approved row
manifest hash. This is **not** legal approval and is marked
`HUMAN_APPROVAL_REQUIRED` in the approval register.

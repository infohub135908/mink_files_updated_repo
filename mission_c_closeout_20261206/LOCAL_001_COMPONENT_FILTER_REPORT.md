# LOCAL-001 — Component Filter Report

**Source:** `MINK-LOCAL-001` — MINK Local Licensed Source Corpus
**Raw evidence:** `D:\mink_mission_staging\raw\MINK-LOCAL-001\licensed\`
**Provenance manifest:** `fetch_manifest.json` (15 tracked files + manifest)
**Staged output:** `staging/LOCAL-001.filtered.clean.jsonl.gz`
**Component manifest:** `staging/LOCAL-001.component_manifest.csv`
**Leak test:** **PASS** (0 excluded hashes present in the staged output)
**Legal status:** staged filter prepared; **human approval still required**

---

## 1. Component classification

| Action | Files | Bytes |
|---|---:|---:|
| `INCLUDE_PERMISSIVE` (training source) | 8 | 670,479 |
| `EVIDENCE_ONLY_NOT_CORPUS` (license/provenance text) | 7 | 203,058 |
| `EXCLUDE_GPL_COMPONENT` (`git/commit.c`) | 1 | 62,349 |
| **Total tracked files** | **16** | **935,886** |

The GPL-2.0-only component is `git/commit.c` (62,349 bytes,
SHA-256 `9b15575dfcdba3d239cf642c71ce8aec8a3192364a86bcb808fb0f683332389f`).
`git/COPYING` is retained only as license evidence, never as training text.

Retained permissive components: 2 Python (PSF-2.0), 2 Go (BSD-3-Clause),
2 Rust (MIT OR Apache-2.0), 2 Node.js (MIT). No TypeScript source file is present
in the promoted output; its license is evidence only.

## 2. Why the promoted clean file is already safe—and why a staged copy still exists

The promoted `MINK-LOCAL-001.clean.jsonl.gz` contains 8 records, and every one
maps by normalized-text SHA-256 to a permissive source component. It never
contained `git/commit.c`. The staged copy therefore retains all 8 records and
excludes 0 clean records.

The staged copy exists to make the isolation explicit and testable, because the
raw source tree does contain the GPL component. It is not enough to note that
"most records look permissive".

## 3. Verification

| Check | Result |
|---|---|
| Raw tracked files classified | 16 / 16 |
| Promoted clean records mapped to components | 8 / 8 |
| GPL components excluded | 1 |
| GPL hashes present in staged output | 0 |
| Staged retained records | 8 |
| Staged retained bytes | 670,479 source bytes |
| Staged gzip SHA-256 | `b839e86db6e4423e9c2c4b2fdf840b854a341c33ac21e11de761dd1dacf56a18` |
| Component manifest SHA-256 | `75f0b0cef420931ee71fbb7282c9949df2d68f1a4a024c50e605b4edbea6054e` |
| Deterministic re-run | identical hashes |

Provenance is preserved per record through `source_component` and
`source_license` fields added in the staged copy.

## 4. Exact GPL exclusion manifest

The canonical exclusion list is the `EXCLUDE_GPL_COMPONENT` row in
`staging/LOCAL-001.component_manifest.csv`:

- component: `git/commit.c`
- declared license: `GPL-2.0-only`
- bytes: 62,349
- SHA-256: `9b15575dfcdba3d239cf642c71ce8aec8a3192364a86bcb808fb0f683332389f`
- action: `EXCLUDE_GPL_COMPONENT`
- reason: avoid copyleft propagation
- present in promoted clean: **False**

## 5. Residual legal question for human decision

> **Q-L1:** May the project use the 8 permissive components (PSF-2.0, BSD-3-Clause,
> MIT, Apache-2.0) after excluding `git/commit.c`, under a policy that treats the
> exclusion as sufficient separation?

Recommended treatment: accept after filtering, conditioned on the approved
component-manifest hash above. This is **not** legal approval and is marked
`HUMAN_APPROVAL_REQUIRED` in the approval register.

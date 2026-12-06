# Mission C — Legal Review Package

**Prepared:** 2026-12-06
**Author role:** licensing-evidence analyst (not a lawyer, not an approver)
**Scope:** the 41 acquired sources that could enter training, plus the excluded
format case and the 84 sources never acquired in this mission.

This package identifies obligations and exact decisions. It does **not** grant
legal approval. Every status below is `HUMAN_APPROVAL_REQUIRED`.

---

## 1. Headline counts

| Group | Count |
|---|---:|
| Source candidates reconciled | 130 |
| Acquired and non-empty in recovery | 41 |
| Acquired but unsupported format (SCI-010) | 1 |
| Never acquired in this mission (explicit holds / exclusions) | 88 |
| Acquired sources needing a human legal decision | **41** |
| Acquired with preliminary acceptable license | 38 |
| Acquired mixed-license requiring a filter | 3 |
| Legal verdict counts across all 130 | see matrix |

No candidate is marked `ACCEPT`. `PRELIMINARY_ACCEPTABLE` means only that the
available evidence does not show a conflict; it is not authorization.

## 2. The three mixed-license sources

### 2.1 MINK-LOCAL-001 — GPL component isolation

- Raw tree contains `git/commit.c` under **GPL-2.0-only**.
- The promoted clean output contains only 8 permissive records; the GPL file was
  never promoted.
- Staged filter excludes the GPL component and proves 0 leakage.
- Evidence: `LOCAL_001_COMPONENT_FILTER_REPORT.md`,
  `staging/LOCAL-001.component_manifest.csv`
  (SHA-256 `75f0b0ce…`).
- **Decision Q-L1:** approve the component filter and the use of the 8
  permissive components.

### 2.2 MINK-LOW-006 — per-row SPDX allowlist

- 4,632 rows; per-row SPDX: 4,249 MIT, 208 Apache-2.0, 120 BSD-3-Clause,
  55 GPL-3.0.
- Proposed allowlist: `mit`, `apache-2.0`, `bsd-3-clause`.
- 55 GPL rows (245,800 bytes) excluded; 0 leakage.
- Evidence: `LOW_006_PER_ROW_LICENSE_REPORT.md`,
  `staging/LOW-006.per_row_license_manifest.csv`
  (SHA-256 `2d8e090b…`).
- **Decision Q-L2:** approve the allowlist and the GPL-row exclusion.

### 2.3 MINK-SCI-021 — mixed MIT + NEC noncommercial

- Repository `LICENSE.txt` is MIT **"except where otherwise stated"**.
- 20 files embed an NEC academic/non-profit **noncommercial research-only**
  agreement (330,274 bytes). These were missed by the earlier registry.
- Staged filter excludes the 20 noncommercial files, the license text, and one
  unmapped notebook; 212 records retained.
- MIT notice preserved byte-for-byte:
  SHA-256 `53015b22…`.
- Evidence: `SCI_021_ATTRIBUTION_VERIFICATION.md`,
  `staging/SCI-021.component_manifest.csv`
  (SHA-256 `000655c8…`).
- **Decision Q-L3:** approve the mixed-license filter and the notice pack.

## 3. The 38 preliminary-acceptable acquired sources

These have a verified permissive license (MIT, Apache-2.0, BSD, CC-BY-4.0,
CC0, ODC-By, etc.) with no noncommercial clause identified in the available
evidence. They still need:

- confirmation that the license covers the **data**, not only repository code;
- confirmation of any upstream/per-file terms;
- confirmation that attribution/notice obligations are satisfied where present.

The source-by-source evidence, local license-file hashes, and obligations are in
`LICENSING_EVIDENCE_MATRIX.csv`.

**Decision Q-L4:** approve the general permissive-source policy for these 38
sources, or name exceptions.

## 4. Excluded / held sources

- **SCI-010:** license evidence acceptable, but the dataset is raw genomic
  sequence and is excluded on format/value grounds (see
  `SCI_010_FINAL_DISPOSITION.md`). No legal conflict needs resolution.
- **16 sources:** license missing or unclear → `NOT_ACCEPTABLE_WITHOUT_NEW_EVIDENCE`.
- **5 sources:** license incompatible → `NOT_ACCEPTABLE`.
- **3 sources:** no data → `NOT_ACCEPTABLE_NO_DATA`.
- **88 sources:** never acquired; remote claims were not independently
  re-verified in this mission. They are held, not accepted.

## 5. Exact questions requiring a human

| ID | Question |
|---|---|
| Q-L1 | May we rely on the LOCAL-001 component filter and use its 8 permissive records? |
| Q-L2 | May we adopt the LOW-006 three-license allowlist and exclude GPL-3.0 rows? |
| Q-L3 | May we use the 212 filtered SCI-021 records with the preserved MIT notice? |
| Q-L4 | Does the project approve the general permissive-source policy for the other 38 acquired sources? |
| Q-L5 | Does the project accept that the 88 never-acquired sources are held, not accepted? |

Recorded in `HUMAN_APPROVAL_REGISTER.csv`.

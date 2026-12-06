# SCI-021 — Attribution and Notice Verification

**Source:** `MINK-SCI-021` — PDEBench (`pdebench/PDEBench`)
**Raw evidence:** `D:\mink_mission_staging\raw\MINK-SCI-021\pdebench__PDEBench.zip`
**Promoted clean records:** 234
**Staged output:** `staging/SCI-021.filtered.clean.jsonl.gz`
**Notice pack:** `staging/SCI-021_notice_pack/`
**Component manifest:** `staging/SCI-021.component_manifest.csv`
**Legal status:** filtered; **human approval still required**

---

## 1. Material finding: repository-level MIT is not uniform

`PDEBench-main/LICENSE.txt` says:

> "Except where otherwise stated this code is released under the MIT license.
> Copyright 2022 NEC Labs Europe GmbH, Stuttgart University, CSIRO and PDEbench
> contributors"

The exception clause is real. Twenty (20) Python files carry an embedded
**NEC Laboratories Europe "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL
RESEARCH USE ONLY"** agreement. Those files are:

- `pdebench/data_gen/data_gen_NLE/AdvectionEq/advection_exact_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/AdvectionEq/advection_multi_solution_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/BurgersEq/burgers_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/BurgersEq/burgers_multi_solution_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/CompressibleFluid/CFD_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/CompressibleFluid/CFD_multi_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/Data_Merge.py`
- `pdebench/data_gen/data_gen_NLE/ReactionDiffusionEq/reaction_diffusion_2D_multi_solution_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/ReactionDiffusionEq/reaction_diffusion_Hydra.py`
- `pdebench/data_gen/data_gen_NLE/ReactionDiffusionEq/reaction_diffusion_multi_solution_Hydra.py`
- `pdebench/models/analyse_result_forward.py`
- `pdebench/models/analyse_result_inverse.py`
- `pdebench/models/fno/utils.py`
- `pdebench/models/inverse/inverse.py`
- `pdebench/models/inverse/train.py`
- `pdebench/models/inverse/utils.py`
- `pdebench/models/metrics.py`
- `pdebench/models/train_models_forward.py`
- `pdebench/models/train_models_inverse.py`
- `pdebench/models/unet/utils.py`

**Consequence:** the earlier registry entry "SCI-021 = MIT with notice
obligation" was incomplete. The source is a mixed-license source. The 20
noncommercial files (330,274 UTF-8 bytes) are excluded and must never enter
training.

## 2. Filter composition

| Category | Records | Bytes | Action |
|---|---:|---:|---|
| Repository MIT default (no contrary file statement) | 210 | — | retain |
| Explicit MIT header | 2 | — | retain |
| NEC noncommercial research-only | 20 | 330,274 | **exclude** |
| License text | 1 | 1,206 | exclude (evidence only) |
| Unmapped notebook conversion | 1 | 1,448 | quarantine |
| **Total** | **234** | | **212 retained** |

The single unmapped record is a Jupyter notebook converted to `# [code]` cell
text, so it does not hash-match a raw zip entry. It is quarantined rather than
silently retained.

Leak test: **PASS** — 0 excluded noncommercial hashes appear in the staged output.

## 3. Notice preservation

The required MIT notice is preserved byte-for-byte, extracted directly from the
zip:

- `staging/SCI-021_notice_pack/PDEBench-LICENSE.txt`
- bytes: 1,207
- SHA-256: `53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9`

A human-readable attribution file is included:

- `staging/SCI-021_notice_pack/ATTRIBUTION.md`
- SHA-256: `d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400`

`FINAL_CORPUS_README.md` and `FINAL_CORPUS_MANIFEST.json` both carry the notice
reference and the noncommercial exclusion, so the notice survives final
packaging. The manifest records the notice hash; the README reproduces the
attribution and exclusion statement.

## 4. Verification

| Check | Result |
|---|---|
| Zip entries | 281 |
| Promoted clean records | 234 |
| Mapped to zip entries | 233 |
| Retained | 212 |
| Excluded noncommercial | 20 |
| Leak test | PASS |
| Staged gzip SHA-256 | `9d19c1092cabe004b037e0d7af23f02574ee96de2c934183263be0d847fd4801` |
| Component manifest SHA-256 | `000655c898fb61aeea6291dfa0c71bd56d15c0313cd93f4730227a0f812b97a1` |
| Notice SHA-256 | `53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9` |
| Deterministic re-run | identical hashes |

## 5. Residual legal question for human decision

> **Q-L3:** May the project use the 212 retained PDEBench records under the
> repository MIT notice, with the 20 NEC noncommercial files excluded, and does
> the preserved notice pack satisfy the attribution obligation?

Recommended treatment: accept after filtering with notice preservation. This is
**not** legal approval and is marked `HUMAN_APPROVAL_REQUIRED` in the approval
register.

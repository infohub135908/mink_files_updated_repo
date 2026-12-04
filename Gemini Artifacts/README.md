# MINK AI — Master Dataset Research & Corpus Selection (Gemini Artifacts)

Authoritative dataset discovery, independent source/license verification, sample deduplication audit, and consolidated selection registry for **MINK AI** (`mission-c-dataset-inventory`).

## Key Deliverables

- **`MINK_MASTER_DATASET_SELECTION.csv`**: Consolidated master dataset selection CSV (`130` records × `73` required schema columns, UTF-8, `0` validation errors).
  - `CORE_SELECTED`: **71** (`PUBLIC_UNGATED`, verified permissive licenses, commercial-compatible, no copyleft/share-alike/NC restrictions, no unresolved legal issues)
  - `SELECTED_WITH_RESTRICTIONS`: **20** (ShareAlike, GPL/AGPL segregation, per-row license/domain filtering, or benchmark quarantine)
  - `CONDITIONAL_HIGH_VALUE`: **16** (`CONSENT_GATED` / `APPLICATION_GATED` / missing license metadata)
  - `EXCLUDED`: **23** (inaccessible/private data, NC-restricted, stripped license headers, redundant subsets, held-out eval benchmarks, or out-of-modality raw files)
- **Verification & Audit Evidence**:
  - `hf_catalog_table.txt` & `hf_verified_catalog.json` — Hugging Face API metadata, gating status, and card licenses across 145 inspected repositories.
  - `hf_deep_table.txt` & `hf_deep_inspection.json` — Row counts, Parquet byte sizes, README snippets, and first-row schema evidence.
  - `non_hf_summary.txt` & `non_hf_verified.json` — Independent verification of GitHub, Zenodo (`8196385`, `8275861`, `8136017`), UCI (`869`), arXiv, and PubChem FTP sources.
  - `edge_licenses_and_readmes.txt` — Full README/license audits for edge-case candidates (incl. `ScaleAI/SWE-bench_Pro` 11 upstream GPL/AGPL repos, `daVinci-Agency`, `SETA-Env`, `SWE-bench-Science`, `CoderForge-Preview`).
  - `phase4_dedup_report.json` & `phase4_fixed_dedup_and_audit.json` — Artifact HTTP 200 checks, parsed non-system message deduplication rates, and cross-corpus overlap checks against MINK local + MICROCORE Rev 7.3 baselines.
- **Reproducible Scripts**:
  - `build_master_csv.py` — Deterministic CSV builder from verified JSON evidence.
  - `validate_master_csv.py` — Automated schema, gating, license, and MINK-tokenizer placeholder quality gate (`0` errors).
  - `fix_traj_dedup_and_audit.py` — Parsed trajectory deduplication & targeted license audit script.

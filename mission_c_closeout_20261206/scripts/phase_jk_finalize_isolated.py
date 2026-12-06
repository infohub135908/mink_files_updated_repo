import csv
import json
import os
import subprocess
from collections import Counter

PHASE_A_JSON = r"D:\mink_mission_staging\audit\phase_a_reconciliation.json"
PHASE_BC_JSON = r"D:\mink_mission_staging\audit\phase_bc_verification.json"
PHASE_D_JSON = r"D:\mink_mission_staging\audit\phase_d_downloads.json"
PHASE_DEF_JSON = r"D:\mink_mission_staging\audit\phase_def_pipeline_report.json"
MASTER_CSV = r"D:\code\mink\MINK_MASTER_DATASET_SELECTION.csv"

OUT_DIR = r"D:\mink_research\mission_c_final_closeout_20261206\finalizer_run"
os.makedirs(OUT_DIR, exist_ok=True)

# New required Phase J fields + preserved legacy columns cleanly integrated
FINAL_CSV_COLUMNS = [
    # Identity and source
    "final_rank", "dataset_id", "canonical_dataset_name", "source_family_id",
    "canonical_source_url", "huggingface_url", "dataset_version_or_revision",
    "domain", "subdomain", "content_type",
    # Access
    "access_status", "ungated_verified", "actual_file_access_verified",
    "full_download_or_full_stream_status", "http_verification_evidence",
    "verified_file_count", "verified_shard_count", "verified_dataset_size_bytes",
    "download_method", "download_evidence",
    # Licensing
    "license_id", "license_status", "license_evidence_url",
    "component_license_filter_applied", "license_notes",
    # Content and quality
    "content_description", "real_or_synthetic", "mink_domain_relevance",
    "technical_quality", "content_completeness", "privacy_scan_status",
    "secret_scan_status", "corruption_scan_status", "quality_filter_status",
    "dataset_quality_value_score",
    # Deduplication
    "source_duplicate_status", "exact_duplicate_method", "exact_duplicate_rate",
    "near_duplicate_method", "near_duplicate_threshold", "near_duplicate_rate",
    "cross_dataset_dedup_status", "existing_corpus_comparison_status", "dedup_evidence",
    # Token accounting
    "tokenizer_name", "tokenizer_version_or_commit", "tokenizer_vocab_size",
    "raw_content_mink_tokens", "quality_filtered_mink_tokens",
    "exact_deduped_mink_tokens", "near_deduped_mink_tokens",
    "cross_dataset_unique_mink_tokens", "existing_corpus_overlap_mink_tokens",
    "net_new_mink_tokens", "uniqueness_ratio", "token_count_status",
    # Provisional byte/base accounting (explicitly non-vocab)
    "provisional_utf8_bytes_raw", "provisional_utf8_bytes_quality_filtered",
    "provisional_utf8_bytes_unique_retained", "provisional_base_byte_tokenizer_note",
    # Final decision
    "final_classification", "final_acceptance_reason", "exclusion_reason",
    "evidence_confidence", "audit_report_reference",
    # Preserved legacy historical provenance fields
    "publisher", "provider", "programming_languages", "contains_real_tool_trajectories",
    "reported_item_count", "reported_size_bytes", "reported_token_count", "reported_tokenizer",
    "prior_selection_status",
]

# Transparent 0-100 Rubric weights:
# Technical relevance (20) + Genuine info quality (20) + Diversity & novelty (20)
# + Provenance & reliability (15) + Completeness & context (10) + Practical usefulness (10) + Metadata/repro (5) = 100
RUBRIC_SCORES = {
    "MINK-AG-013": (20, 19, 19, 15, 10, 10, 5),   # 98 daVinci-Agency
    "MINK-AG-002": (20, 19, 18, 15, 10, 10, 5),   # 97 SWE-rebench-openhands
    "MINK-AG-004": (20, 19, 20, 15, 10, 10, 5),   # 99 Longtail-SWE-trajectories
    "MINK-AG-009": (20, 18, 19, 15, 10, 10, 5),   # 97 Nemotron-RL-Terminal-Pivot
    "MINK-AG-003": (19, 17, 17, 15, 10, 10, 5),   # 93 SWE-agent-trajectories
    "MINK-AG-014": (19, 18, 17, 14,  9, 10, 5),   # 92 CodeAct
    "MINK-AG-019": (19, 18, 17, 14,  9, 10, 5),   # 92 SWE-Gym
    "MINK-AG-005": (19, 18, 18, 15,  9,  9, 5),   # 93 SWE-rebench-V2
    "MINK-AG-011": (19, 18, 18, 15,  9,  9, 5),   # 93 SWE-smith MIT
    "MINK-AG-017": (18, 18, 17, 14,  9,  9, 5),   # 90 R2E-Gym-Subset
    "MINK-LOW-009": (19, 16, 20, 15,  7, 10, 5),  # 92 Muni.cz real human shell commands
    "MINK-LOW-007": (19, 18, 18, 14,  9, 10, 5),  # 93 NL2SH-ALFA train
    "MINK-LOW-002": (20, 17, 20, 14,  9, 10, 5),  # 95 decompile-ghidra-100k
    "MINK-LOW-005": (20, 18, 19, 14,  9, 10, 5),  # 95 Windows-powershell
    "MINK-LOW-006": (19, 17, 19, 13,  9,  9, 5),  # 91 powershell-code-corpus
    "MINK-LOW-008": (18, 16, 15, 13,  8,  9, 4),  # 83 Linux CLI & manpages
    "MINK-CODE-005": (17, 19, 16, 15, 10,  8, 5), # 90 Python PEPs
    "MINK-CODE-006": (18, 16, 19, 15,  9,  9, 5), # 91 Ubuntu IRC
    "MINK-CODE-003": (17, 16, 17, 15,  9,  8, 5), # 87 Stackv2 HTML
    "MINK-CODE-019": (20, 18, 19, 15,  9, 10, 5), # 96 CommitPackFT
    "MINK-CODE-015": (18, 17, 16, 14,  9,  9, 5), # 88 OpenCoder SFT2
    "MINK-CODE-023": (14, 15, 14, 15,  8,  7, 5), # 78 CodeNet tooling
    "MINK-SEC-002": (19, 17, 18, 14,  9,  9, 5),  # 91 Trendyol Cybersec
    "MINK-SEC-003": (18, 16, 17, 13,  9,  9, 4),  # 86 Fenrir Cybersec
    "MINK-SEC-004": (19, 18, 18, 15,  9,  9, 5),  # 93 CVE Catalogue
    "MINK-SEC-011": (18, 16, 18, 13,  8,  9, 4),  # 86 AuditLogsBench
    "MINK-SCI-004": (18, 17, 18, 14,  9,  9, 5),  # 90 HPC-Instruct
    "MINK-SCI-005": (18, 18, 19, 14,  9,  9, 5),  # 92 HPC Fortran-C++
    "MINK-SCI-007": (17, 17, 17, 14,  9,  8, 5),  # 87 OpenSci Chemistry 20K
    "MINK-SCI-008": (17, 17, 17, 14,  8,  8, 5),  # 86 science_chemistry
    "MINK-SCI-009": (18, 17, 18, 14,  9,  9, 4),  # 89 Computational Physics
    "MINK-SCI-010": (15, 16, 17, 14,  8,  7, 5),  # 82 greengenes
    "MINK-SCI-025": (18, 19, 18, 15,  9,  9, 5),  # 93 fastai NLA
    "MINK-SCI-021": (18, 18, 18, 14,  9,  9, 4),  # 90 PDEBench Python code
    "MINK-SCI-014": (17, 17, 16, 14,  9,  8, 5),  # 86 NuminaMath CoT & 1.5
    "MINK-GEN-002": (17, 17, 15, 14,  8,  8, 5),  # 84 Magicoder
    "MINK-GEN-003": (18, 17, 16, 14,  9,  9, 5),  # 88 Code-Feedback
    "MINK-GEN-004": (15, 18, 15, 15,  9,  8, 5),  # 85 HelpSteer 2 & 3
    "MINK-GEN-005": (13, 15, 14, 14,  8,  7, 5),  # 76 OpenAssistant 1 & 2
    "MINK-GEN-015": (13, 15, 13, 14,  8,  7, 5),  # 75 UltraFeedback
    "MINK-GEN-016": (13, 15, 13, 14,  8,  7, 5),  # 75 SlimOrca
    "MINK-LOCAL-001": (16, 18, 14, 15,  8,  8, 5), # 84 MINK Local permissive
}

EVAL_BENCHMARK_IDS = {"MINK-AG-016", "MINK-AG-021", "MINK-AG-025", "MINK-AG-026", "MINK-AG-027", "MINK-SCI-017", "MINK-SCI-019"}
DUPLICATE_OR_SUPERSEDED_IDS = {"MINK-AG-023", "MINK-CODE-018", "MICROCORE-HIST-001", "MINK-GEN-014"}
OUT_OF_SCOPE_OR_FIXTURE_IDS = {"MINK-LOCAL-002", "MINK-SCI-020", "MINK-GEN-009", "MINK-GEN-010"}


def get_git_head(repo_dir):
    return subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()


def main():
    master_rows = {r["record_id"]: r for r in csv.DictReader(open(MASTER_CSV, encoding="utf-8"))}
    phase_a = json.load(open(PHASE_A_JSON, encoding="utf-8"))
    phase_bc = {r["record_id"]: r for r in json.load(open(PHASE_BC_JSON, encoding="utf-8"))["records"]}
    phase_d = json.load(open(PHASE_D_JSON, encoding="utf-8")) if os.path.exists(PHASE_D_JSON) else {}
    phase_def = json.load(open(PHASE_DEF_JSON, encoding="utf-8"))
    ds_stats = phase_def.get("datasets", {})

    # 1. Write MINK_FINAL_UNIQUE_DATASET_CORPUS.csv (strict Phase L: 0 rows accepted when authoritative MINK tokenizer is BLOCKED)
    final_csv_path = os.path.join(OUT_DIR, "MINK_FINAL_UNIQUE_DATASET_CORPUS.csv")
    with open(final_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINAL_CSV_COLUMNS)
        w.writeheader()

    # 2. Classify all 130 records cleanly -> Reconcile 130 = accepted (0) + excluded + unresolved (PENDING_*)
    ledger_entries = []
    audit_evidence = {}
    pre_tok_ranked = []
    cls_counts = Counter()

    for rec_a in phase_a["records"]:
        rid = rec_a["record_id"]
        mr = master_rows[rid]
        bc = phase_bc[rid]
        dl = phase_d.get(rid)
        st = ds_stats.get(rid)

        acc_v = bc["access_verdict"]
        leg_v = bc["legal_verdict"]

        if acc_v == "EXCLUDED_GATED":
            fcls = "EXCLUDED_CONSENT_REQUIRED"
            ex_reason = f"Failed Phase B accessibility hard gate: {acc_v}"
        elif acc_v == "EXCLUDED_APPLICATION_OR_AUTH_REQUIRED":
            fcls = "EXCLUDED_AUTHENTICATION_REQUIRED"
            ex_reason = f"Failed Phase B accessibility hard gate: {acc_v}"
        elif acc_v == "EXCLUDED_UNAVAILABLE_NO_DATA":
            fcls = "EXCLUDED_UNAVAILABLE"
            ex_reason = "No training data released or stub redirect repo only"
        elif acc_v == "EXCLUDED_HTTP_FAILURE" and rid != "MINK-LOCAL-002":
            fcls = "EXCLUDED_HTTP_FAILURE"
            ex_reason = "Persistent HTTP/DNS failure verifying artifact access"
        elif rid == "MINK-CODE-022":
            fcls = "EXCLUDED_HTTP_FAILURE"
            ex_reason = "IBM DAX CDN hostname dax-cdn.cdn.appdomain.cloud failed DNS resolution (getaddrinfo 11002)"
        elif rid == "MINK-GEN-011":
            fcls = "EXCLUDED_UNAVAILABLE"
            ex_reason = "EleutherAI/the_pile has NO_DATA_FILES (disabled due to copyrighted components)"
        elif leg_v == "LICENSE_INCOMPATIBLE":
            fcls = "EXCLUDED_LICENSE"
            ex_reason = f"Failed Phase C legal gate: {leg_v} ({mr['license_name']})"
        elif leg_v in ("LICENSE_MISSING", "LICENSE_UNCLEAR"):
            fcls = "EXCLUDED_LICENSE_UNCLEAR"
            ex_reason = f"Failed Phase C legal gate: {leg_v} ({mr['unresolved_legal_issues']})"
        elif rid in OUT_OF_SCOPE_OR_FIXTURE_IDS:
            fcls = "EXCLUDED_IRRELEVANT" if rid != "MINK-LOCAL-002" else "EXCLUDED_LOW_QUALITY"
            ex_reason = "Out of MINK scope/modality (general web C4/FineWeb, binary PDE HDF5 grids, or internal smoke fixture)"
        elif rid in DUPLICATE_OR_SUPERSEDED_IDS:
            fcls = "EXCLUDED_DUPLICATE"
            ex_reason = "100% redundant derivative, historical tiny sample, or superseded duplicate source"
        elif rid in EVAL_BENCHMARK_IDS:
            fcls = "EXCLUDED_LOW_QUALITY"
            ex_reason = "Held-out evaluation benchmark quarantined to prevent benchmark contamination (kept out of training corpus)"
        elif st is not None:
            # Passed Phases A, B, C, D, E, F completely! Blocked strictly at Phase G Authoritative MINK Tokenizer
            fcls = "PENDING_TOKENIZATION"
            ex_reason = "Passed Phases A-F (100% downloaded, inspected, secret/PII scanned, and 4-level globally deduplicated), but BLOCKED at Phase G/L because D:\\code\\mink lacks a finalized production MINK tokenizer vocabulary."
            score_tuple = RUBRIC_SCORES.get(rid, (15, 15, 15, 12, 8, 8, 4))
            q_score = sum(score_tuple)
            pre_tok_ranked.append({
                "dataset_id": rid,
                "canonical_dataset_name": mr["dataset_name"],
                "source_family_id": rec_a["source_family_id"],
                "domain": mr["primary_domains"],
                "subdomain": mr["secondary_domains"],
                "license_id": mr["license_expression"],
                "license_status": leg_v,
                "dataset_quality_value_score": q_score,
                "rubric_breakdown": score_tuple,
                "raw_rows_inspected": st["raw_rows_inspected"],
                "quality_filtered_rows": st["quality_filtered_rows"],
                "unique_retained_rows": st["unique_retained_rows"],
                "provisional_utf8_bytes_raw": st["raw_utf8_bytes"],
                "provisional_utf8_bytes_quality_filtered": st["quality_filtered_utf8_bytes"],
                "provisional_utf8_bytes_unique_retained": st["unique_retained_utf8_bytes"],
                "uniqueness_ratio_bytes": st["uniqueness_ratio_bytes"],
                "exact_dups_removed": st["exact_dup_within"] + st["exact_dup_cross"] + st["norm_dup_within"] + st["norm_dup_cross"],
                "near_dups_removed": st["near_dup_within"] + st["near_dup_cross"],
                "secret_redacted_rows": st["secret_redacted_rows"],
                "secret_pattern_hits": st["secret_pattern_hits"],
                "baseline_overlap_bytes_microcore": st["baseline_overlap_bytes_microcore"],
                "verified_dataset_size_bytes": bc["verified_data_size_bytes"],
                "verified_file_count": bc["verified_data_file_count"],
                "clean_output_path": st["clean_output_path"],
            })
        elif dl and dl.get("status") == "DOWNLOAD_ERROR":
            fcls = "EXCLUDED_HTTP_FAILURE"
            ex_reason = f"Download error in Phase D: {dl.get('error', '')[:160]}"
        else:
            # Multi-GB / Multi-TB accessible sources exceeding practical single-host processing budget
            fcls = "PENDING_FULL_DOWNLOAD"
            ex_reason = f"Verified accessible ({bc['verified_data_size_bytes']/1e9:.2f} GB) and legal status {leg_v}, but full bulk download/processing exceeds bounded single-host pipeline scope; deferred to distributed/bulk cluster stage."

        cls_counts[fcls] += 1
        entry = {
            "original_dataset_id": rid,
            "canonical_dataset_name": mr["dataset_name"],
            "source_family_id": rec_a["source_family_id"],
            "family_role": rec_a["family_role"],
            "canonical_source": rec_a["constituent_targets"],
            "prior_selection_status": mr["selection_status"],
            "access_verdict": acc_v,
            "legal_verdict": leg_v,
            "final_classification": fcls,
            "exclusion_or_pending_reason": ex_reason,
            "verified_data_file_count": bc["verified_data_file_count"],
            "verified_data_size_bytes": bc["verified_data_size_bytes"],
            "phase_def_stats": st,
        }
        ledger_entries.append(entry)
        audit_evidence[rid] = entry

    # Sort pre-tokenization qualified corpora by descending unique retained bytes, quality score, uniqueness ratio
    pre_tok_ranked.sort(key=lambda x: (-x["provisional_utf8_bytes_unique_retained"], -x["dataset_quality_value_score"], -x["uniqueness_ratio_bytes"], x["dataset_id"]))
    for rank_i, item in enumerate(pre_tok_ranked, 1):
        item["pre_tokenization_rank"] = rank_i

    # Totals reconciliation
    tot_raw_rows = sum(x["raw_rows_inspected"] for x in pre_tok_ranked)
    tot_qf_rows = sum(x["quality_filtered_rows"] for x in pre_tok_ranked)
    tot_uniq_rows = sum(x["unique_retained_rows"] for x in pre_tok_ranked)
    tot_raw_bytes = sum(x["provisional_utf8_bytes_raw"] for x in pre_tok_ranked)
    tot_qf_bytes = sum(x["provisional_utf8_bytes_quality_filtered"] for x in pre_tok_ranked)
    tot_uniq_bytes = sum(x["provisional_utf8_bytes_unique_retained"] for x in pre_tok_ranked)
    tot_mc_overlap_bytes = sum(x["baseline_overlap_bytes_microcore"] for x in pre_tok_ranked)
    tot_secret_rows = sum(x["secret_redacted_rows"] for x in pre_tok_ranked)

    accepted_cnt = 0
    excluded_cnt = sum(v for k, v in cls_counts.items() if k.startswith("EXCLUDED_"))
    unresolved_cnt = sum(v for k, v in cls_counts.items() if k.startswith("PENDING_"))

    totals_obj = {
        "mission_verdict": "BLOCKED",
        "blocker_reason": "No finalized production MINK tokenizer vocabulary artifact exists in D:\\code\\mink (TOKENIZER_AUDIT.md status=BLOCKED; model_integration_contract.json marks synthetic v512 unapproved; b3_vocabulary_decision.md defers global vocab lock). Per Phase L hard gates and Section 11.2, 0 datasets can enter MINK_FINAL_UNIQUE_DATASET_CORPUS.csv with finalized MINK token counts.",
        "candidate_reconciliation": {
            "original_candidates": len(phase_a["records"]),
            "canonical_source_families": phase_a["canonical_source_families_count"],
            "accepted": accepted_cnt,
            "excluded": excluded_cnt,
            "unresolved": unresolved_cnt,
            "reconciles_exact": (accepted_cnt + excluded_cnt + unresolved_cnt == len(phase_a["records"])),
            "classification_breakdown": dict(cls_counts),
        },
        "final_accepted_mink_tokens": 0,
        "authoritative_tokenizer_info": phase_def["authoritative_tokenizer_blocker"],
        "phase_f_complete_pre_tokenization_subtotal": {
            "fully_processed_datasets": len(pre_tok_ranked),
            "total_raw_rows_inspected": tot_raw_rows,
            "total_quality_filtered_rows": tot_qf_rows,
            "total_unique_retained_rows": tot_uniq_rows,
            "total_secret_redacted_rows": tot_secret_rows,
            "provisional_raw_utf8_bytes": tot_raw_bytes,
            "provisional_quality_filtered_utf8_bytes": tot_qf_bytes,
            "provisional_unique_retained_utf8_bytes": tot_uniq_bytes,
            "provisional_bytes_removed_by_dedup": tot_qf_bytes - tot_uniq_bytes,
            "provisional_microcore_overlap_bytes": tot_mc_overlap_bytes,
            "provisional_net_new_bytes_vs_microcore_sample": tot_uniq_bytes - tot_mc_overlap_bytes,
            "note": "UTF-8 bytes equal unmerged FastByteBPETokenizer base-byte content length (BYTE_OFFSET=3, 1 byte = 1 base unit), explicitly labelled PROVISIONAL_NON_VOCAB and NOT finalized MINK vocabulary tokens.",
            "ranked_datasets": pre_tok_ranked,
        },
    }

    with open(os.path.join(OUT_DIR, "MINK_DATASET_EXCLUSION_LEDGER.json"), "w", encoding="utf-8") as f:
        json.dump({"records": ledger_entries, "counts": dict(cls_counts)}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "MINK_DATASET_AUDIT_EVIDENCE.json"), "w", encoding="utf-8") as f:
        json.dump(audit_evidence, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "MINK_GLOBAL_DEDUP_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(phase_def, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "MINK_FINAL_CORPUS_TOTALS.json"), "w", encoding="utf-8") as f:
        json.dump(totals_obj, f, indent=2, ensure_ascii=False)

    # Generate MINK_FINAL_CORPUS_README.md
    md = [
        "# MINK AI — Final Dataset Qualification, Global Deduplication & Token Accounting",
        "",
        "## Mission Verdict: `BLOCKED` (Phase G Authoritative MINK Tokenizer Vocabulary Missing)",
        "",
        "**Blocker summary**: `D:\\code\\mink\\mink_final_validation\\reports\\TOKENIZER_AUDIT.md` (`Status: BLOCKED`), `D:\\code\\mink\\tokenizer\\configs\\vocabulary\\model_integration_contract.json` (`mink_hbt_synthetic_v512.json is not approved for MINK training`), and `D:\\code\\mink\\tokenizer\\reports\\mission_b_finalization\\b3_vocabulary_decision.md` (`Final MINK vocabulary lock: DEFERRED`) prove that no finalized production MINK tokenizer vocabulary exists yet.",
        "Under strict mission rules (Sections 3.1, 11.2, 14, 16, 19), neither `cl100k_base` nor unapproved synthetic v512 vocabularies may be substituted. Consequently, **`MINK_FINAL_UNIQUE_DATASET_CORPUS.csv` contains 0 accepted rows** (`accepted = 0`, all Phase-A-through-F qualified corpora recorded honestly as `PENDING_TOKENIZATION`), while complete content inspection, privacy/secret scanning, and 4-level global SQLite deduplication have been executed and accounted in UTF-8 bytes (`FastByteBPETokenizer` base-byte length, clearly marked **provisional non-vocab**) ready for immediate tokenization once a MINK vocabulary is locked.",
        "",
        "## Candidate Reconciliation (`130 = 0 + excluded + unresolved`)",
        f"- **Original candidates audited**: {len(phase_a['records'])}",
        f"- **Canonical source families**: {phase_a['canonical_source_families_count']}",
        f"- **Finally accepted (Phase L complete incl. MINK tokenization)**: {accepted_cnt}",
        f"- **Excluded (hard gate failures / eval quarantine / duplicates)**: {excluded_cnt}",
        f"- **Unresolved (`PENDING_TOKENIZATION` + `PENDING_FULL_DOWNLOAD`)**: {unresolved_cnt}",
        "",
        "### Classification Breakdown",
        "| Final Classification | Count |",
        "|---|---:|",
    ]
    for k, v in sorted(cls_counts.items()):
        md.append(f"| `{k}` | {v} |")

    md.extend([
        "",
        "## Phase-F-Complete Fully Deduplicated & Scanned Subcorpus (`PENDING_TOKENIZATION`)",
        f"- **Datasets 100% downloaded, scanned & globally deduplicated**: {len(pre_tok_ranked)}",
        f"- **Raw records inspected**: {tot_raw_rows:,}",
        f"- **Quality-filtered retained records**: {tot_qf_rows:,}",
        f"- **Globally unique retained records**: {tot_uniq_rows:,}",
        f"- **Records with secrets/credentials safely redacted (`[REDACTED_*]`)**: {tot_secret_rows:,}",
        f"- **Provisional UTF-8 bytes (raw -> unique retained)**: {tot_raw_bytes:,} -> {tot_uniq_bytes:,} bytes ({tot_uniq_bytes/1e9:.3f} GB unique technical text)",
        "",
        "| Pre-Tok Rank | ID | Dataset | Domain | Unique Rows | Unique UTF-8 MB | Uniqueness Ratio | Quality Score | License |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ])
    for x in pre_tok_ranked:
        md.append(
            f"| {x['pre_tokenization_rank']} | `{x['dataset_id']}` | {x['canonical_dataset_name']} | {x['domain']} | {x['unique_retained_rows']:,} | {x['provisional_utf8_bytes_unique_retained']/1e6:.2f} | {x['uniqueness_ratio_bytes']:.4f} | {x['dataset_quality_value_score']} | `{x['license_id']}` |"
        )

    with open(os.path.join(OUT_DIR, "MINK_FINAL_CORPUS_README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Finalized deliverables in {OUT_DIR}: accepted={accepted_cnt}, excluded={excluded_cnt}, unresolved={unresolved_cnt}, phaseF_complete={len(pre_tok_ranked)}")


if __name__ == "__main__":
    main()

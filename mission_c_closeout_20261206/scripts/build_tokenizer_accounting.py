"""Build tokenizer comparison, token accounting, and corpus manifest artifacts.

All values are either (a) real prior measurements copied with their source, or
(b) explicitly NOT_RUN / NOT_MEASURED. Nothing is estimated or fabricated.
"""
from __future__ import annotations

import csv
import json
import os

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
AUDIT = os.path.join(ROOT, "audit")

CQA = json.load(open(os.path.join(STAGING, "audit", "content_quality_audit.json"),
                     encoding="utf-8"))
PFD = json.load(open(os.path.join(STAGING, "audit", "phase_f_dataset_dispositions.json"),
                     encoding="utf-8"))
DISPOSITIONS = {e["record_id"]: e for e in PFD["entries"]}
LIC = json.load(open(os.path.join(ROOT, "audit", "licensing_evidence_matrix.json"),
                     encoding="utf-8"))
LIC_BY_ID = {r["record_id"]: r for r in LIC["records"]}
ART = json.load(open(os.path.join(ROOT, "audit", "tokenizer_artifact_hashes.json"),
                     encoding="utf-8"))
CONTRACT = json.load(open(os.path.join(ROOT, "audit", "tokenizer_contract_check.json"),
                          encoding="utf-8"))

# ---------------------------------------------------------------- tokenizer comparison
# Real B.3 pooled_clean sweep (authoritative prior measurement, source:
# reports/mission_b_finalization/b3_vocab_sweep.csv, documented in
# MINK_TOKENIZER_VOCABULARY_RESEARCH.md).
B3 = {
    512:   (1.7753, 0.490606, None, 0.148),
    1024:  (2.2405, 0.356235, None, 0.253),
    4096:  (3.0477, 0.199905, 0.612, 0.641),
    8192:  (3.3592, 0.146620, 0.436, 1.030),
    16384: (3.6362, 0.100006, 0.264, 1.750),
}
# Synthetic v512 measurements from benchmark_results.csv.
SYN = {
    "byte_bpe":   dict(bpt=1.745891, tpb=0.572773, enc_bps=680190.77, tokens=58652, status="MEASURED_SYNTHETIC_NON_PRODUCTION"),
    "byte_unigram": dict(bpt=1.493408, tpb=0.669609, enc_bps=1082193.89, tokens=68568, status="MEASURED_SYNTHETIC_NON_PRODUCTION"),
}

rows = []
for algo in ("byte_bpe", "byte_unigram"):
    for vocab in (8192, 16384, 24576, 32768, 48000):
        if algo == "byte_bpe" and vocab in B3:
            bpt, tpb, util, gap = B3[vocab]
            rows.append(dict(
                candidate=f"mink_{algo}_v{vocab}", algorithm=algo, vocab_size=vocab,
                status="MEASURED_REAL_CORPUS_B3", corpus="pooled_clean (403,607 B source / 329,221 B held out)",
                bytes_per_token=bpt, tokens_per_byte=tpb,
                merge_utilisation=util if util is not None else "",
                heldout_gap_pct=gap, encode_bytes_per_second="",
                eligible_for_production="NO",
                note="Prior B.3 real-corpus measurement reused; not retrained in Mission C.",
                evidence="MINK_TOKENIZER_VOCABULARY_RESEARCH.md / b3_vocab_sweep.csv",
            ))
        elif algo == "byte_bpe" and vocab == 512:
            s = SYN["byte_bpe"]
            rows.append(dict(
                candidate="mink_byte_bpe_v512_synthetic", algorithm=algo, vocab_size=vocab,
                status=s["status"], corpus="synthetic mixed_100k fixture",
                bytes_per_token=s["bpt"], tokens_per_byte=s["tpb"],
                merge_utilisation="", heldout_gap_pct="",
                encode_bytes_per_second=s["enc_bps"], eligible_for_production="NO",
                note="Synthetic artifact; contract-valid but explicitly not approved for training.",
                evidence="benchmark_results.csv; tokenizer_artifact_hashes.json",
            ))
        else:
            rows.append(dict(
                candidate=f"mink_{algo}_v{vocab}", algorithm=algo, vocab_size=vocab,
                status="NOT_RUN_ELIGIBLE_CORPUS_ABSENT", corpus="",
                bytes_per_token="", tokens_per_byte="", merge_utilisation="",
                heldout_gap_pct="", encode_bytes_per_second="",
                eligible_for_production="NO",
                note=("No approved, privacy-cleared, benchmark-cleared eligible corpus exists; "
                      "training an unapproved tokenizer is forbidden by the mission gates."),
                evidence="MISSION_C_CLOSEOUT_REPORT.md (Phase G gate open)",
            ))
# Append the synthetic v512 real-measurement rows for both algorithms.
for algo in ("byte_bpe", "byte_unigram"):
    s = SYN[algo]
    rows.append(dict(
        candidate=f"mink_{algo}_v512_synthetic", algorithm=algo, vocab_size=512,
        status=s["status"], corpus="synthetic mixed_100k fixture",
        bytes_per_token=s["bpt"], tokens_per_byte=s["tpb"],
        merge_utilisation="", heldout_gap_pct="",
        encode_bytes_per_second=s["enc_bps"], eligible_for_production="NO",
        note="Synthetic artifact; contract-valid but explicitly not approved for training.",
        evidence="benchmark_results.csv; tokenizer_artifact_hashes.json",
    ))

cols = ["candidate", "algorithm", "vocab_size", "status", "corpus", "bytes_per_token",
        "tokens_per_byte", "merge_utilisation", "heldout_gap_pct",
        "encode_bytes_per_second", "eligible_for_production", "note", "evidence"]
with open(os.path.join(ROOT, "TOKENIZER_CANDIDATE_COMPARISON.csv"), "w",
          encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# ---------------------------------------------------------------- token accounting
per = []
for rid, d in sorted(CQA["datasets"].items()):
    per.append(dict(
        dataset_id=rid, records=d["records"], utf8_bytes=d["text_bytes"],
        mink_tokens=None, token_status="NOT_MEASURED",
        tokenizer_version=None, tokenizer_hash=None,
        reason="No finalized production MINK tokenizer; token counts forbidden.",
    ))
per.append(dict(
    dataset_id="MINK-SCI-010", records=0, utf8_bytes=0,
    mink_tokens=None, token_status="NOT_MEASURED_EXCLUDED",
    tokenizer_version=None, tokenizer_hash=None,
    reason="Excluded unsupported biological sequence; contributes 0 records and 0 bytes.",
))

acct = {
    "schema": "mink_token_accounting/1",
    "generated_utc": "2026-12-06T15:15:00Z",
    "status": "NOT_MEASURED",
    "tokenizer_version": None,
    "tokenizer_hash": None,
    "tokenizer_algorithm": None,
    "tokenizer_vocab_size": None,
    "reason": ("No finalized production MINK tokenizer exists. The only artifacts are "
               "synthetic v512 fixtures explicitly not approved for training. Token counts "
               "must never be derived from cl100k_base, GPT-Nano, substitute tokenizers, or "
               "estimated ratios."),
    "prohibited_substitutes": ["cl100k_base", "GPT-Nano", "synthetic_v512",
                               "byte_length_as_token_proxy", "estimated_ratios"],
    "per_dataset": per,
    "totals": {
        "datasets": 42,
        "records": CQA["totals"]["records"],
        "utf8_bytes": CQA["totals"]["text_bytes"],
        "mink_tokens": None,
        "token_status": "NOT_MEASURED",
    },
}
with open(os.path.join(ROOT, "MINK_TOKEN_ACCOUNTING.json"), "w", encoding="utf-8") as f:
    json.dump(acct, f, indent=2)
    f.write("\n")

cols = ["dataset_id", "records", "utf8_bytes", "mink_tokens", "token_status",
        "tokenizer_version", "tokenizer_hash", "reason"]
with open(os.path.join(ROOT, "MINK_TOKEN_ACCOUNTING.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in per:
        w.writerow({**r, "mink_tokens": "NOT_MEASURED" if r["mink_tokens"] is None else r["mink_tokens"],
                    "tokenizer_version": r["tokenizer_version"] or "",
                    "tokenizer_hash": r["tokenizer_hash"] or ""})

# ---------------------------------------------------------------- corpus manifest
manifest_entries = []
for rid, d in sorted(CQA["datasets"].items()):
    disp = DISPOSITIONS.get(rid, {})
    lic = LIC_BY_ID.get(rid, {})
    legal = disp.get("legal_verdict", "")
    filt = {
        "MINK-LOCAL-001": "COMPONENT_FILTER_APPLIED_GPL_EXCLUDED",
        "MINK-LOW-006": "PER_ROW_SPDX_FILTER_APPLIED_GPL_ROWS_EXCLUDED",
        "MINK-SCI-021": "MIXED_LICENSE_FILTER_APPLIED_NONCOMMERCIAL_EXCLUDED",
    }.get(rid, "NO_SOURCE_LEVEL_FILTER_REQUIRED")
    manifest_entries.append(dict(
        dataset_id=rid,
        promoted_clean_file=f"{rid}.clean.jsonl.gz",
        records=d["records"],
        utf8_bytes=d["text_bytes"],
        domain=disp.get("raw_formats") and "" or "",
        license_verdict=legal,
        license_preliminary=lic.get("preliminary_decision", ""),
        source_filter=filt,
        privacy_status="PENDING_FULL_SCAN",
        benchmark_status="PENDING_FULL_SCAN",
        mink_tokens=None,
        token_status="NOT_MEASURED",
        included_in_training_corpus=False,
        inclusion_reason="Human legal, privacy, benchmark and tokenizer approvals are open.",
    ))
manifest_entries.append(dict(
    dataset_id="MINK-SCI-010",
    promoted_clean_file=None,
    records=0,
    utf8_bytes=0,
    license_verdict=DISPOSITIONS.get("MINK-SCI-010", {}).get("legal_verdict", ""),
    license_preliminary=LIC_BY_ID.get("MINK-SCI-010", {}).get("preliminary_decision", ""),
    source_filter="EXCLUDED_UNSUPPORTED_BIOLOGICAL_SEQUENCE",
    privacy_status="NOT_APPLICABLE",
    benchmark_status="NOT_APPLICABLE",
    mink_tokens=None,
    token_status="NOT_MEASURED_EXCLUDED",
    included_in_training_corpus=False,
    inclusion_reason="Raw genomic FASTA/TSV; excluded on format and value grounds.",
))

manifest = {
    "schema": "mink_final_corpus_manifest/1",
    "status": "BLOCKED_PENDING_APPROVALS",
    "training_ready": False,
    "accepted_datasets": 0,
    "acquired_datasets": 42,
    "non_empty_datasets": 41,
    "unsupported_datasets": 1,
    "records": CQA["totals"]["records"],
    "utf8_bytes": CQA["totals"]["text_bytes"],
    "mink_tokens": None,
    "token_status": "NOT_MEASURED",
    "notice_pack": {
        "SCI-021": {
            "license_file": "staging/SCI-021_notice_pack/PDEBench-LICENSE.txt",
            "license_sha256": "53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9",
            "attribution_file": "staging/SCI-021_notice_pack/ATTRIBUTION.md",
            "attribution_sha256": "d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400",
        }
    },
    "tokenizer": {
        "status": "NOT_FINALIZED",
        "algorithm": None,
        "vocab_size": None,
        "hash": None,
        "synthetic_artifacts": ART,
        "contract_checks_passed": CONTRACT["checks_passed"],
        "contract_checks_total": CONTRACT["checks_total"],
    },
    "datasets": manifest_entries,
}
with open(os.path.join(ROOT, "FINAL_CORPUS_MANIFEST.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

print("comparison rows", len(rows))
print("accounting rows", len(per),
      "records", acct["totals"]["records"], "bytes", acct["totals"]["utf8_bytes"])
print("manifest datasets", len(manifest_entries))

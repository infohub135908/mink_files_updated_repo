"""Build the corrected approval packet and register (V2).

All ten approvals remain PENDING. This builder never writes an approval, an
approval date, an approving authority, or an evidence-of-approval value.
Evidence is corrected to the reconciled counts and explicitly lists the known
limitations (match-limit census NOT_RUN, decontamination gaps, SCI-021 promoted
clean still unfiltered, no redacted corpus, no production tokenizer).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "approval")
LIC = os.path.join(W, "licensing")
PRIV = os.path.join(W, "privacy")
EVAL = os.path.join(V2, "evaluation")
ELIG = os.path.join(V2, "eligible_corpus")
TOK = os.path.join(V2, "tokenizer")


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def artifact(rel: str) -> dict:
    p = os.path.join(V2, rel.replace("/", os.sep))
    return {"path": "CORRECTION_RELEASE_V2/" + rel,
            "sha256": sha(p) if os.path.exists(p) else None,
            "present": os.path.exists(p)}


def main() -> int:
    lic = json.load(open(os.path.join(LIC, "..", "CORRECTION_RELEASE_V2", "licensing",
                                     "LICENSING_RECONCILIATION.json"), encoding="utf-8"))
    priv = json.load(open(os.path.join(PRIV, "..", "CORRECTION_RELEASE_V2", "privacy",
                                      "PRIVACY_AUDIT_REPORT.json"), encoding="utf-8"))
    integ = json.load(open(os.path.join(V2, "privacy", "corpus_integrity_audit.json"),
                           encoding="utf-8"))
    ev = json.load(open(os.path.join(EVAL, "MINK_EVALUATION_MANIFEST_V2.json"), encoding="utf-8"))
    el = json.load(open(os.path.join(ELIG, "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json"),
                        encoding="utf-8"))
    contract = json.load(open(os.path.join(TOK, "TOKENIZER_MODEL_CONTRACT_REPORT.json"),
                              encoding="utf-8"))
    plan = json.load(open(os.path.join(TOK, "TOKENIZER_EXPERIMENT_PLAN.json"), encoding="utf-8"))

    if lic["status"] != "RECONCILED_PENDING_A01_A05":
        raise SystemExit("licence reconciliation not in expected pending state")
    if priv["privacy_clearance_status"] != "BLOCKED":
        raise SystemExit("privacy clearance unexpectedly changed")
    if integ["status"] != "PASS":
        raise SystemExit("corpus integrity audit not PASS")
    if el["status"] != "BLOCKED_NO_ELIGIBLE_CORPUS":
        raise SystemExit("eligible corpus unexpectedly changed")

    filters = lic["filters"]
    retained = filters["retained_sizes"]
    no_local = lic["evidence"]["no_local_license_file_acquired"]
    no_local_ids = [r["record_id"] for r in no_local]
    if len(no_local) != 5:
        raise SystemExit(f"expected 5 no-local licences, got {len(no_local)}")

    common = {
        "status": "PENDING",
        "approval_evidence": "",
        "approval_date": "",
        "approval_authority": "",
        "approvals_inferred": False,
    }

    packet = {
        "schema": "mink_approval_packet/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mission": "MINK CORPUS APPROVAL AND TOKENIZER FINALIZATION — CORRECTION RELEASE V2",
        "status": "ALL_APPROVALS_PENDING",
        "approvals_completed": 0,
        "approvals_total": 10,
        "note": ("This packet supersedes the provisional v1 packet for planning purposes. "
                 "No approval is inferred. Every gate remains PENDING until an authorized "
                 "human records an explicit decision, date, and authority."),
        "evidence_artifacts": {
            "licensing_reconciliation": artifact("licensing/LICENSING_RECONCILIATION.json"),
            "privacy_audit": artifact("privacy/PRIVACY_AUDIT_REPORT.json"),
            "corpus_integrity_audit": artifact("privacy/corpus_integrity_audit.json"),
            "privacy_scan_state": {"path": "privacy/privacy_scan4_state.json",
                                    "sha256": sha(os.path.join(PRIV, "privacy_scan4_state.json"))},
            "evaluation_manifest_v2": artifact("evaluation/MINK_EVALUATION_MANIFEST_V2.json"),
            "evaluation_union": artifact("evaluation/EVALUATION_RESERVATION_UNION.csv"),
            "eligible_corpus_v2": artifact("eligible_corpus/FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json"),
            "tokenizer_contract": artifact("tokenizer/TOKENIZER_MODEL_CONTRACT_REPORT.json"),
            "tokenizer_plan": artifact("tokenizer/TOKENIZER_EXPERIMENT_PLAN.json"),
        },
        "A-01": {
            "id": "A-01",
            "title": "Permissive-source policy for acquired sources",
            "decision_type": "PROJECT_OWNER_WITH_LEGAL_COUNSEL",
            "evidence": [
                "130 candidates: 0 accepted, 46 excluded/not acquired, 84 held.",
                "42 datasets acquired: 41 non-empty, 1 unsupported-format (MINK-SCI-010).",
                "109 licence evidence rows across 37 acquired sources; all 109 size/hash verified.",
                "5 acquired sources have no local licence file: " + ", ".join(no_local_ids) + ".",
                "88 candidate rows remain REMOTE_CLAIM_ONLY_NOT_REVERIFIED; a remote claim is not a local grant.",
                "37 acquired sources have primary local evidence hashed; 5 have none.",
                "Licence statuses remain LEGAL_REVIEW_REQUIRED or ACCEPT_AFTER_FILTERING_PENDING_APPROVAL.",
                f"LICENSING_RECONCILIATION.json SHA-256: {artifact('licensing/LICENSING_RECONCILIATION.json')['sha256']}",
            ],
            "recommendation": (
                "Approve a permissive-source policy only for sources whose file/dataset-level "
                "coverage is verified by counsel. Do not treat repository-level or remote "
                "dataset-card claims as grants. Hold GPL/copyleft, non-commercial, share-alike, "
                "and unclear sources. The five no-local-licence sources require separate "
                "counsel review and must not be auto-approved."
            ),
            "alternatives": [
                "More restrictive: approve only CC0 / public-domain sources (excludes most of the corpus).",
                "More permissive: accept remote claims without local evidence (rejected as unsafe).",
            ],
            "impact_if_approved": "38 non-filtered sources could proceed to privacy/benchmark gates; 0 records become training-eligible until all other gates close.",
            "impact_if_rejected": "All 41 non-empty acquired sources remain blocked; corpus stays at 0 training-eligible records.",
            "blocked_if_pending": "A-02, A-03, A-04, A-06, A-07, A-08, A-10",
            "requires_external_review": True,
            "project_owner_can_decide": True,
            "legal_review_required": True,
            **common,
        },
        "A-02": {
            "id": "A-02",
            "title": "LOCAL-001 GPL component filter",
            "decision_type": "PROJECT_OWNER_WITH_LEGAL_COUNSEL",
            "evidence": [
                "8 permissive components retained: 8 records / 670,471 UTF-8 bytes.",
                "1 GPL-2.0-only component (git/commit.c) excluded; it is not a retained corpus record.",
                "Filtered file and component manifest are byte-identical to Mission C.",
                "Leak test: 40 distinctive GPL source markers checked, 0 present in filtered output; excluded component present_in_promoted_clean=False.",
                f"Filter SHA-256: {filters['files'][0]['sha256']}",
                f"Manifest SHA-256: {filters['files'][1]['sha256']}",
            ],
            "recommendation": "Approve the component filter: exclude the GPL-2.0 component, retain the 8 permissive components, and preserve the filter manifest as evidence.",
            "alternatives": [
                "Reject the filter: exclude LOCAL-001 entirely (loses 8 records).",
                "Include the GPL component: introduces copyleft obligations without counsel approval (not recommended).",
            ],
            "impact_if_approved": "LOCAL-001 contributes 8 records / 670,471 bytes to the logical eligible corpus.",
            "impact_if_rejected": "LOCAL-001 contributes 0 records.",
            "blocked_if_pending": "A-10",
            "requires_external_review": True,
            "project_owner_can_decide": True,
            "legal_review_required": True,
            **common,
        },
        "A-03": {
            "id": "A-03",
            "title": "LOW-006 per-row SPDX allowlist (MIT/Apache-2.0/BSD-3-Clause)",
            "decision_type": "PROJECT_OWNER_WITH_LEGAL_COUNSEL",
            "evidence": [
                "Raw rows: 4,632 (MIT 4,249; Apache-2.0 208; BSD-3-Clause 120; GPL-3.0 55).",
                "Retained: 4,517 rows / 36,116,924 UTF-8 bytes.",
                "55 GPL-3.0 rows excluded; 60 allowed rows dropped by quality/dedup.",
                "Filtered file and per-row manifest are byte-identical to Mission C.",
                "Leak test: 0 excluded GPL row hashes present in filtered output.",
                f"Filter SHA-256: {filters['files'][2]['sha256']}",
                f"Manifest SHA-256: {filters['files'][3]['sha256']}",
            ],
            "recommendation": "Approve the per-row SPDX allowlist and the 55-row GPL exclusion. The filter is deterministic and leak-tested.",
            "alternatives": [
                "Expand the allowlist to GPL-3.0 (requires separate copyleft opinion).",
                "Reject LOW-006 entirely (loses 4,517 rows).",
            ],
            "impact_if_approved": "LOW-006 contributes 4,517 records / 36,116,924 bytes to the logical eligible corpus.",
            "impact_if_rejected": "LOW-006 contributes 0 records.",
            "blocked_if_pending": "A-10",
            "requires_external_review": True,
            "project_owner_can_decide": True,
            "legal_review_required": True,
            **common,
        },
        "A-04": {
            "id": "A-04",
            "title": "SCI-021 mixed-licence filter + notice pack + record-level exclusion",
            "decision_type": "PROJECT_OWNER_WITH_LEGAL_COUNSEL",
            "evidence": [
                "Filtered logical corpus: 212 records / 379,911 UTF-8 bytes retained.",
                "22 rows excluded: 20 NEC non-commercial rows + 1 licence text + 1 unmapped; 332,928 UTF-8 bytes.",
                "The promoted clean file still contains all 234 rows; it is NOT filtered in place.",
                "Record-level exclusion hashes are listed in eligible_corpus/SCI_021_EXCLUDED_RECORD_HASHES.csv.",
                "Filtered staging file and component manifest are byte-identical to Mission C.",
                "Retained composition: 210 repository-MIT-default + 2 explicit-MIT records; repository-level MIT does not prove file-level coverage.",
                "Notice pack preserved: PDEBench-LICENSE.txt and ATTRIBUTION.md.",
                "Leak test: 0 excluded row hashes present in filtered output.",
                f"Filter SHA-256: {filters['files'][4]['sha256']}",
                f"Manifest SHA-256: {filters['files'][5]['sha256']}",
            ],
            "recommendation": (
                "Approve the SCI-021 filter and require record-level removal of the 22 excluded "
                "hashes from the promoted clean corpus before training. Confirm that repository "
                "MIT genuinely covers the 212 retained files. Preserve the notice pack."
            ),
            "alternatives": [
                "Exclude SCI-021 entirely (loses 212 records / 379,911 bytes).",
                "Accept non-commercial rows (introduces use restrictions; rejected).",
                "Train on the promoted clean without record removal (rejected: would include 22 excluded rows).",
            ],
            "impact_if_approved": "SCI-021 contributes at most 212 records / 379,911 bytes after hash-level exclusion; 0 records are training-eligible until every other gate closes.",
            "impact_if_rejected": "SCI-021 contributes 0 records.",
            "blocked_if_pending": "A-10",
            "requires_external_review": True,
            "project_owner_can_decide": True,
            "legal_review_required": True,
            **common,
        },
        "A-05": {
            "id": "A-05",
            "title": "SCI-010 permanent exclusion (unsupported biological sequence)",
            "decision_type": "PROJECT_OWNER",
            "evidence": [
                "MINK-SCI-010 is acquired but unsupported; it contributes 0 records / 0 bytes.",
                "No FASTA parser or genomic tokenizer exists.",
                "No SCI-010 record appears in the promoted clean corpus or privacy scan.",
            ],
            "recommendation": "Approve permanent exclusion of SCI-010. Do not build a genomic parser for this mission.",
            "alternatives": ["Defer: keeps the one unsupported dataset in the held pool indefinitely."],
            "impact_if_approved": "The unsupported-format hold is closed; corpus accounting stays at 42 acquired / 41 non-empty.",
            "impact_if_rejected": "SCI-010 remains HELD_UNSUPPORTED and does not affect the corpus totals.",
            "blocked_if_pending": "A-10",
            "requires_external_review": False,
            "project_owner_can_decide": True,
            "legal_review_required": False,
            **common,
        },
        "A-06": {
            "id": "A-06",
            "title": "Privacy policy + borderline categories + v4.1 match-limit census",
            "decision_type": "PRIVACY_OWNER",
            "evidence": [
                "v4.0 full-corpus contextual scan complete: 42/42 datasets, 6,973,883 records, 44,592,208,994 UTF-8 bytes.",
                "Unique flagged records: 615,224 = 450,781 QUARANTINE_RECORD + 164,443 RETAIN_PENDING_JUSTIFICATION.",
                "Dominant classes: PROBABLE_PERSONAL 420,507; PUBLIC_ORGANIZATIONAL_CONTACT 164,443; AMBIGUOUS 15,696; CONFIRMED_SECRET 12,968; CONFIRMED_PAYMENT_DATA 1,610.",
                "53,452 flagged records matched multiple rules; unique multi-class counts were NOT_MEASURED in v4 output.",
                "23/23 v4 regression fixtures pass.",
                "No redacted corpus exists; redacted_output_sha256 is empty for all privacy rows.",
                "V4 stopped at 200 matches per record without recording truncation. The full match-limit census is NOT_RUN.",
                "V4.1 removes silent truncation (10,000 hard cap) and adds match_count / match_limit_200_reached / classification_complete; v4.1 has 7 passing integrity tests but has NOT been run on the full corpus.",
                f"PRIVACY_AUDIT_REPORT.json SHA-256: {artifact('privacy/PRIVACY_AUDIT_REPORT.json')['sha256']}",
                f"Corpus integrity audit: {integ['totals']['datasets_audited']}/42 PASS, 0 SHA mismatches, all 615,224 flagged hashes found.",
            ],
            "recommendation": (
                "Approve the policy only after reviewing the documented limitations: quarantine "
                "CONFIRMED_SECRET, CONFIRMED_PAYMENT_DATA, PROBABLE_PERSONAL and AMBIGUOUS; "
                "retain PUBLIC_ORGANIZATIONAL_CONTACT only with justification; retain "
                "SYNTHETIC_OR_EXAMPLE and FALSE_POSITIVE. Require a v4.1 full-corpus rerun and "
                "a redaction/withdrawal decision before any privacy clearance. Scan completion "
                "alone is not clearance."
            ),
            "alternatives": [
                "More restrictive: quarantine every flagged record (including organizational contacts).",
                "More permissive: clear low-risk classes without review (rejected).",
            ],
            "impact_if_approved": "Unlocks privacy review of 615,224 flagged records; no training-eligible records until redaction/withdrawal and all other gates are approved.",
            "impact_if_rejected": "Privacy gate stays blocked; 0 training-eligible records.",
            "blocked_if_pending": "A-08, A-10",
            "requires_external_review": True,
            "project_owner_can_decide": True,
            "legal_review_required": True,
            **common,
        },
        "A-07": {
            "id": "A-07",
            "title": "Authoritative MINK evaluation manifest + decontamination policy",
            "decision_type": "BENCHMARK_OWNER",
            "evidence": [
                "V3 strong-eval reservations: 7,257; V4 strong-eval detections: 6,903; V4 ⊆ V3.",
                "V3-only historical reservations: 354; V4-only: 0; conservative union held: 7,257.",
                "Union CSV contains hashes and rule IDs only; no prompts, answers, or reference solutions.",
                "EVAL-001 (SWE-rebench-V2, AG-005): 32,079 parquet rows verified; task-level carving NOT PERFORMED.",
                "EVAL-002 (NuminaMath-CoT test): 100 rows verified; split-level reservation only; exact overlap probe found 1 problem match in a 200,000-record window, not a full certification.",
                "EVAL-003 is tokenizer-eval-only; EVAL-004/005/006 are record-level conservative reservations; EVAL-007 is a hash hold-list, not a task benchmark.",
                "Implemented matching: exact SHA-256, record-hash hold-list, benchmark-marker substring (heuristic).",
                "NOT implemented: normalized-text, task-ID join, reference-solution, near-duplicate, semantic matching.",
                f"MINK_EVALUATION_MANIFEST_V2.json SHA-256: {artifact('evaluation/MINK_EVALUATION_MANIFEST_V2.json')['sha256']}",
            ],
            "recommendation": (
                "Confirm which suites are intended as held-out MINK evaluations and approve the "
                "exclusion scope for each (dataset / split / record). The 7,257-record union is "
                "a conservative reservation, not an authoritative benchmark. Approve additional "
                "decontamination methods before certifying complete decontamination."
            ),
            "alternatives": [
                "Hold the entire 7,257-record union at record level (conservative; current default).",
                "Release V3-only records (rejected: they are historical reservations).",
            ],
            "impact_if_approved": "Benchmark exclusion policy becomes authoritative for the named suites; 0 records become training-eligible until licence/privacy/tokenizer gates close.",
            "impact_if_rejected": "All 7,257 reserved records remain held; benchmark gate stays blocked.",
            "blocked_if_pending": "A-08, A-10",
            "requires_external_review": False,
            "project_owner_can_decide": True,
            "legal_review_required": False,
            **common,
        },
        "A-08": {
            "id": "A-08",
            "title": "Production tokenizer algorithm + vocabulary selection",
            "decision_type": "TOKENIZER_LEAD_WITH_MODEL_OWNER",
            "evidence": [
                "Production tokenizer: NONE. Production vocabulary: NONE. MINK tokens: NOT_MEASURED.",
                "Model vocabulary is 48,000; 313M params = 313,467,904 (actual match); 41M pilot = 41,103,872.",
                "Tied embeddings; special IDs PAD=0, BOS=1, EOS=2, bytes 3..258.",
                "34/34 contract checks and loss/gradient equivalence passed on a synthetic vocab-512 artifact only.",
                "Byte-BPE historical B.3 sample: 403,607 bytes, 2.5020 bytes/token at 32k and 2.5281 at 48k; not a production measurement.",
                "Byte-Unigram was not adequately tested on the same approved real corpus.",
                "Experiment plan: byte-BPE and byte-Unigram at 8,192 / 16,384 / 24,576 / 32,768 / 48,000 on identical approved training and holdout data.",
                f"TOKENIZER_EXPERIMENT_PLAN.json SHA-256: {artifact('tokenizer/TOKENIZER_EXPERIMENT_PLAN.json')['sha256']}",
            ],
            "recommendation": (
                "Do not preselect 48,000. After A-01..A-07 produce a non-empty approved corpus, "
                "train both algorithms at all five vocabulary sizes on identical data, evaluate "
                "compression, utilization, held-out gap, domain coverage, throughput, memory, "
                "training time, and embedding-parameter cost, then select jointly with the model owner."
            ),
            "alternatives": [
                "Preselect 48,000 (rejected: model configuration is not tokenizer evidence).",
                "Use an external/pretrained tokenizer (prohibited for this mission).",
            ],
            "impact_if_approved": "Authorizes the tokenizer experiment, not a production tokenizer; token counts remain NOT_MEASURED until a frozen tokenizer exists.",
            "impact_if_rejected": "No tokenizer experiment; model cannot be trained on MINK.",
            "blocked_if_pending": "A-10",
            "requires_external_review": False,
            "project_owner_can_decide": False,
            "legal_review_required": False,
            **common,
        },
        "A-09": {
            "id": "A-09",
            "title": "Residual technical risks acceptance",
            "decision_type": "TECHNICAL_OWNER",
            "evidence": [
                "Full match-limit regex census is NOT_RUN; sample results are bounded and not a census.",
                "V4 full scan is historical evidence; v4.1 has NOT been run on the full corpus.",
                "No redacted corpus artifact exists; quarantine actions are recorded but not applied to a training artifact.",
                "Decontamination lacks normalized-text, task-ID, reference-solution, near-duplicate, and semantic matching.",
                "SCI-021 promoted clean still contains 22 rows that must be excluded by hash.",
                "5 acquired sources have no local licence file; 88 candidate rows are remote-claim-only.",
                "20 candidates were not acquired; 84 candidates remain held; 0 accepted.",
                "Token counts and production tokenizer remain NOT_MEASURED / NONE.",
            ],
            "recommendation": (
                "Do not accept residual risks as cleared. Record them as open risks and require "
                "the v4.1 full-corpus match-limit census, a redaction/withdrawal plan, complete "
                "decontamination scoping, SCI-021 record removal, and licence closure before A-10."
            ),
            "alternatives": [
                "Accept risks with explicit waivers (requires named technical owner and documented rationale).",
                "Reject: keep all gates closed (current default).",
            ],
            "impact_if_approved": "Residual risks become documented debt; they do not make any record training-eligible.",
            "impact_if_rejected": "Risks remain blocking; 0 training-eligible records.",
            "blocked_if_pending": "A-10",
            "requires_external_review": False,
            "project_owner_can_decide": True,
            "legal_review_required": False,
            **common,
        },
        "A-10": {
            "id": "A-10",
            "title": "Final corpus acceptance",
            "decision_type": "PROJECT_OWNER",
            "evidence": [
                "Final training allowlist is header-only: 0 datasets, 0 records, 0 bytes.",
                "All ten approval gates: 0/10 approved.",
                "Eligible corpus V2 status: BLOCKED_NO_ELIGIBLE_CORPUS.",
                "Token counts: NOT_MEASURED; production tokenizer: NONE.",
                "The corrected release is internally reconciled but not approved.",
                f"FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json SHA-256: {artifact('eligible_corpus/FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json')['sha256']}",
            ],
            "recommendation": "Do NOT approve the final corpus until A-01..A-09 are explicitly resolved. A-10 authorizes an exact corpus hash manifest, not a prose description.",
            "alternatives": ["Approve a partial corpus (requires a new explicit allowlist and all upstream gates for those records)."],
            "impact_if_approved": "Would authorize training on the exact approved allowlist; currently impossible because the allowlist is empty.",
            "impact_if_rejected": "Training stays blocked; corpus remains a recovery artifact only.",
            "blocked_if_pending": "None (terminal gate)",
            "requires_external_review": False,
            "project_owner_can_decide": True,
            "legal_review_required": False,
            **common,
        },
    }

    for i in range(1, 11):
        key = f"A-{i:02d}"
        if packet[key]["status"] != "PENDING":
            raise SystemExit(f"{key} is not PENDING")
        if packet[key]["approval_evidence"] or packet[key]["approval_date"] or packet[key]["approval_authority"]:
            raise SystemExit(f"{key} contains approval data")

    packet_path = os.path.join(OUT, "FINAL_APPROVAL_DECISION_PACKET_V2.json")
    with open(packet_path, "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2)
        f.write("\n")

    register_path = os.path.join(OUT, "APPROVAL_REGISTER_V2.csv")
    with open(register_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["approval_id", "title", "decision_type", "required_approver",
                    "status", "approval_evidence", "approval_date", "approval_authority",
                    "approvals_inferred"])
        for i in range(1, 11):
            a = packet[f"A-{i:02d}"]
            w.writerow([a["id"], a["title"], a["decision_type"], a["decision_type"],
                        "PENDING", "", "", "", "False"])

    md = f"""# MINK Approval Packet V2 (Correction Release)

Generated: `{packet['generated_utc']}`  
Status: **ALL APPROVALS PENDING** — **0 / 10 approved**

No approval is inferred. `approval_evidence`, `approval_date`, and
`approval_authority` are empty for every gate. Any future decision must be
recorded by an authorized human with explicit evidence.

## Gate summary

| Gate | Decision owner | Status | Core evidence |
|---|---|---|---|
| A-01 | Project owner + counsel | PENDING | 42 acquired; 37 with local evidence; 5 no local file; 0 accepted |
| A-02 | Project owner + counsel | PENDING | LOCAL-001: 8 records / 670,471 B; GPL component excluded; leak test pass |
| A-03 | Project owner + counsel | PENDING | LOW-006: 4,517 records / 36,116,924 B; 55 GPL rows excluded |
| A-04 | Project owner + counsel | PENDING | SCI-021: 212 / 379,911 B retained; 22 rows / 332,928 B must be removed; promoted clean still has 234 |
| A-05 | Project owner | PENDING | SCI-010 unsupported; 0 records |
| A-06 | Privacy owner | PENDING | v4 scan 42/42, 615,224 flagged; match-limit census NOT_RUN; no redaction artifact |
| A-07 | Benchmark owner | PENDING | 7,257-record conservative reservation; no authoritative suite |
| A-08 | Tokenizer lead + model owner | PENDING | no production tokenizer; tokens NOT_MEASURED |
| A-09 | Technical owner | PENDING | open residual risks, decontamination gaps |
| A-10 | Project owner | PENDING | empty training allowlist |

## Blocking statement

The correction release is complete as a **fail-closed evidence package**, not as
an approved corpus. Training remains blocked. Token counts remain
`NOT_MEASURED`. The final training allowlist is empty.
"""
    with open(os.path.join(OUT, "APPROVAL_PACKET_V2.md"), "w", encoding="utf-8") as f:
        f.write(md)

    summary = {
        "schema": "mink_approval_status/2",
        "generated_utc": packet["generated_utc"],
        "status": "ALL_APPROVALS_PENDING",
        "approvals_completed": 0,
        "approvals_total": 10,
        "gates": {f"A-{i:02d}": "PENDING" for i in range(1, 11)},
        "training_authorized": False,
        "approvals_inferred": False,
        "packet_sha256": sha(packet_path),
        "register_sha256": sha(register_path),
    }
    with open(os.path.join(OUT, "APPROVAL_STATUS_V2.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(json.dumps({"approvals": "0/10", "status": packet["status"],
                      "packet": packet_path, "register": register_path}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

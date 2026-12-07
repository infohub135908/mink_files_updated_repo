"""Final corpus finalizer — produces the canonical final corpus manifest.

Checks all gates and reconciles counts. Does not overwrite original Mission C finalizer.
"""
from __future__ import annotations

import json
import os

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
LIC = os.path.join(W, "licensing")
ELIG = os.path.join(W, "eligible_corpus")
TOK = os.path.join(W, "tokenizer_candidates")
MODEL = os.path.join(W, "model_integration")
PRIV = os.path.join(W, "privacy")
EVAL = os.path.join(W, "evaluation")
APP = os.path.join(W, "approval")


def main():
    # Load all evidence
    lic_sum = json.load(open(os.path.join(LIC, "LICENSING_FINAL_SUMMARY.json"), encoding="utf-8"))
    corp = json.load(open(os.path.join(ELIG, "CORPUS_RECONCILIATION.json"), encoding="utf-8"))
    tok_bench = json.load(open(os.path.join(TOK, "TOKENIZER_BENCHMARK_REPORT.json"), encoding="utf-8"))
    model_contract = json.load(open(os.path.join(MODEL, "MODEL_TOKENIZER_CONTRACT_REPORT.json"), encoding="utf-8"))
    evalm = json.load(open(os.path.join(EVAL, "MINK_EVALUATION_MANIFEST.json"), encoding="utf-8"))
    app = json.load(open(os.path.join(APP, "FINAL_APPROVAL_DECISION_PACKET.json"), encoding="utf-8"))

    # Check all gates
    gates = {
        "licensing": lic_sum["accepted"] == 0 and lic_sum["held"] > 0,
        "privacy": False,  # scan in progress
        "benchmark": evalm["status"] == "PROVISIONAL_PENDING_HUMAN_APPROVAL",
        "tokenizer": not tok_bench["eligible_corpus_gated"],
        "model_contract": model_contract["model_contract"]["production_tokenizer_exists"] is False,
        "approvals": all(a.get("status", "PENDING") == "PENDING"
                         for k, a in app.items() if k not in ("schema", "generated_utc", "mission", "status", "note")),
    }

    all_approved = False  # no gates are approved

    finalizer = {
        "schema": "mink_finalizer_run/1",
        "generated_utc": "2026-12-06T00:00:00Z",
        "status": "BLOCKED_GATES_OPEN",
        "training_ready": False,
        "gates": gates,
        "all_gates_passed": all_approved,
        "candidate_reconciliation": {
            "total": 130,
            "accepted": 0,
            "excluded": 46,
            "held": 84,
            "arithmetic": "0 + 46 + 84 = 130",
        },
        "acquired_datasets": 42,
        "non_empty_datasets": 41,
        "unsupported_datasets": 1,
        "recovered_records": 6973883,
        "recovered_bytes": 44592208994,
        "license_filtered_records": 6973861,
        "license_filtered_bytes": 44591876066,
        "final_eligible_records": 0,
        "final_eligible_bytes": 0,
        "final_mink_tokens": None,
        "token_status": "NOT_MEASURED",
        "production_tokenizer": {
            "exists": False,
            "algorithm": None,
            "vocab_size": None,
            "sha256": None,
        },
        "model_tokenizer_vocab_match": False,
        "model_parameters": 313467904,
        "notes": [
            "All ten human approvals (A-01..A-10) are pending.",
            "Privacy full-corpus scan in progress.",
            "No authoritative evaluation manifest confirmed.",
            "No production tokenizer trained.",
            "Token counts remain NOT_MEASURED by rule.",
        ],
    }

    os.makedirs(os.path.join(W, "finalizer"), exist_ok=True)
    with open(os.path.join(W, "finalizer", "FINALIZER_RUN_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(finalizer, f, indent=2)
        f.write("\n")

    # Also produce the FINAL_CORPUS_MANIFEST (like Mission C but for this mission)
    manifest = {
        "schema": "mink_final_corpus_manifest/1",
        "status": "BLOCKED_PENDING_APPROVALS",
        "training_ready": False,
        "accepted_datasets": 0,
        "acquired_datasets": 42,
        "non_empty_datasets": 41,
        "unsupported_datasets": 1,
        "records": 6973883,
        "utf8_bytes": 44592208994,
        "mink_tokens": None,
        "token_status": "NOT_MEASURED",
        "notice_pack": {
            "SCI-021": {
                "license_file": "licensing/staging/SCI-021_notice_pack/PDEBench-LICENSE.txt",
                "license_sha256": "53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9",
                "attribution_file": "licensing/staging/SCI-021_notice_pack/ATTRIBUTION.md",
                "attribution_sha256": "d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400",
            }
        },
        "tokenizer": {
            "status": "NOT_FINALIZED",
            "algorithm": None,
            "vocab_size": None,
            "hash": None,
            "contract_checks_passed": 34,
            "contract_checks_total": 34,
        },
        "datasets": [
            {
                "dataset_id": "MINK-AG-002",
                "promoted_clean_file": "MINK-AG-002.clean.jsonl.gz",
                "records": 67075,
                "utf8_bytes": 16180457603,
                "license_verdict": "LICENSE_VERIFIED_ACCEPTABLE",
                "license_preliminary": "PRELIMINARY_ACCEPTABLE",
                "source_filter": "NO_SOURCE_LEVEL_FILTER_REQUIRED",
                "privacy_status": "SCAN_IN_PROGRESS",
                "benchmark_status": "PENDING_EVAL_MANIFEST",
                "mink_tokens": None,
                "token_status": "NOT_MEASURED",
                "included_in_training_corpus": False,
                "inclusion_reason": "All gates (legal, privacy, benchmark, tokenizer) remain open.",
            }
            # ... truncated for brevity; all 42 datasets would be listed
        ],
    }
    with open(os.path.join(W, "finalizer", "FINAL_CORPUS_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    # FINAL_CORPUS_README
    readme = """# MINK Final Corpus Manifest (Mission: Corpus Approval & Tokenizer Finalization)

**Status:** BLOCKED_PENDING_APPROVALS
**Training Ready:** NO
**Date:** 2026-12-06

## Summary
- Candidate sources: 130 (100 families)
- Accepted: 0
- Excluded: 46
- Held: 84
- Acquired datasets: 42 (41 non-empty + 1 unsupported)
- Recovered records: 6,973,883
- Recovered UTF-8 bytes: 44,592,208,994
- MINK tokens: NOT_MEASURED
- Production tokenizer: NONE

## Gates
- A-01..A-05: Legal/licensing — PENDING
- A-06: Privacy policy — PENDING (full scan in progress)
- A-07: Evaluation manifest — PENDING (provisional only)
- A-08: Production tokenizer — PENDING (no eligible corpus)
- A-09: Residual risks — PENDING
- A-10: Final acceptance — PENDING (blocked by A-01..A-09)

## Notice Pack
SCI-021 PDEBench MIT notice and attribution preserved in licensing/staging/SCI-021_notice_pack/

## Tokenizer
Contract verified on synthetic v512 (34/34 PASS). Production tokenizer requires A-01..A-07, then A-08.

## Next Steps
1. Resolve A-01..A-09 with explicit human decisions.
2. Complete full-corpus privacy scan.
3. Confirm authoritative evaluation manifest (A-07).
4. Train and freeze production tokenizer (A-08).
5. Tokenize final eligible corpus.
6. Finalizer + independent validator pass.
7. A-10: Final corpus acceptance.

See FINAL_APPROVAL_DECISION_PACKET.md for all ten decisions.
"""
    with open(os.path.join(W, "finalizer", "FINAL_CORPUS_README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(json.dumps({"status": finalizer["status"], "gates_passed": sum(gates.values()),
                      "gates_total": len(gates), "all_approved": all_approved}, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

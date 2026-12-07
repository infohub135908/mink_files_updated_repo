"""Build the provisional MINK evaluation manifest and contamination evidence.

No canonical manifest exists (verified). This reserves the strongest available
eval-shaped assets for human confirmation (A-07) and keeps internal engineering
benchmarks separate. Nothing is declared approved.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
RAW = os.path.join(STAGING, "raw")
CLEAN = os.path.join(STAGING, "clean")


def sha(p, cap=600 * 1024 * 1024):
    if not os.path.exists(p):
        return None, "MISSING"
    sz = os.path.getsize(p)
    if sz > cap:
        return None, f"DEFERRED_LARGE_ASSET_{sz}_BYTES"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest(), None


def main():
    state = json.load(open(os.path.join(OLD, "audit", "privacy_benchmark_scan3_state.json"), encoding="utf-8"))
    strong_by = {k: v["strong_eval_records"] for k, v in state["completed"].items() if v["strong_eval_records"]}
    bench_counts = {}
    for v in state["completed"].values():
        for k, c in v.get("benchmark_counts", {}).items():
            bench_counts[k] = bench_counts.get(k, 0) + c

    def file_entry(path):
        h, note = sha(path)
        return {"path": path, "bytes": os.path.getsize(path) if os.path.exists(path) else None,
                "sha256": h, "hash_note": note}

    ntest = os.path.join(RAW, "MINK-SCI-014", "project-numina__NuminaMath-CoT", "data",
                         "test-00000-of-00001.parquet")
    ag005 = os.path.join(RAW, "MINK-AG-005", "nebius__SWE-rebench-V2", "data",
                         "train-00000-of-00001.parquet")
    b3split = os.path.join(r"D:\code\mink", "tokenizer", "reports", "mission_b_finalization",
                           "b3_split_manifest.csv")
    b3clean = os.path.join(r"D:\code\mink", "tokenizer", "reports", "mission_b_finalization",
                           "b3_clean_corpus_manifest.csv")
    ag004dir = os.path.join(RAW, "MINK-AG-004", "nebius__Longtail-SWE-trajectories", "data")
    ag003dir = os.path.join(RAW, "MINK-AG-003", "nebius__SWE-agent-trajectories", "data")
    ag002dir = os.path.join(RAW, "MINK-AG-002", "nebius__SWE-rebench-openhands-trajectories", "data")

    def dir_files(d, exts=(".parquet", ".json", ".jsonl", ".csv")):
        out = []
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(exts):
                    out.append(file_entry(os.path.join(d, f)))
        return out

    suites = [
        {
            "evaluation_id": "EVAL-001",
            "name": "SWE-rebench-V2 (AG-005) tasks",
            "type": "SWE-bench-style held-out candidate",
            "confidence": "CONFIRMED_EVAL_SHAPED",
            "status": "RESERVE_PENDING_HUMAN_APPROVAL",
            "source_dataset": "MINK-AG-005",
            "task_count": 32079,
            "fields": ["instance_id", "gold_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "docker/pytest spec"],
            "files": [file_entry(ag005)],
            "intended_use": "Reserve as canonical held-out SWE task suite; exclude from tokenizer and LM training.",
            "expected_exclusion_scope": "DATASET_LEVEL",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "Eval-shaped SWE task file, but shipped inside the training parquet; requires carving.",
            "required_human_confirmation": True,
        },
        {
            "evaluation_id": "EVAL-002",
            "name": "NuminaMath-CoT official test split",
            "type": "True upstream held-out split (math reasoning)",
            "confidence": "CONFIRMED_HELD_OUT_SPLIT",
            "status": "RESERVE_PENDING_HUMAN_APPROVAL",
            "source_dataset": "MINK-SCI-014",
            "task_count": 100,
            "fields": ["source", "problem", "solution", "messages"],
            "files": [file_entry(ntest)],
            "intended_use": "Reserve as held-out math evaluation; exclude matching records from training.",
            "expected_exclusion_scope": "SPLIT_LEVEL",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "README declares train/test split; test parquet present.",
            "required_human_confirmation": True,
        },
        {
            "evaluation_id": "EVAL-003",
            "name": "Tokenizer B.3 held-out / leave-one-project-out split",
            "type": "Tokenizer-quality held-out split (NOT language-model eval)",
            "confidence": "CONFIRMED_TOKENIZER_HOLDOUT",
            "status": "SEPARATE_TOKENIZER_EVAL_ONLY",
            "source_dataset": "MINK-LOCAL-001 (9 licensed files)",
            "task_count": None,
            "fields": ["historical_file_level", "leave_one_project_out"],
            "files": [file_entry(b3split), file_entry(b3clean)],
            "intended_use": "Tokenizer compression/quality evaluation only; do not treat as LM benchmark.",
            "expected_exclusion_scope": "TOKENIZER_EVAL_ONLY",
            "authorization": "INTERNAL",
            "confidence_note": "Confirmed split metadata; explicitly tokenizer-scoped.",
            "required_human_confirmation": False,
        },
        {
            "evaluation_id": "EVAL-004",
            "name": "Longtail-SWE trajectories (AG-004) eval-shaped records",
            "type": "Agent-trajectory eval candidate",
            "confidence": "PROBABLE",
            "status": "HOLD_FOR_EVAL_REVIEW",
            "source_dataset": "MINK-AG-004",
            "task_count": strong_by.get("MINK-AG-004", 0),
            "fields": ["instance_id", "patch", "test_patch", "fail_to_pass", "pass_to_pass"],
            "files": dir_files(ag004dir),
            "intended_use": "Hold strong-eval records; decide whether the dataset is eval or training.",
            "expected_exclusion_scope": "RECORD_LEVEL (STRONG_EVAL_RECORD)",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "6,652 strong markers; SWE-bench smoke residue reported upstream.",
            "required_human_confirmation": True,
        },
        {
            "evaluation_id": "EVAL-005",
            "name": "SWE-rebench-openhands trajectories (AG-002) eval-shaped records",
            "type": "Agent trajectory eval candidate",
            "confidence": "PROBABLE",
            "status": "HOLD_FOR_EVAL_REVIEW",
            "source_dataset": "MINK-AG-002",
            "task_count": strong_by.get("MINK-AG-002", 0),
            "fields": ["instance_id", "patch", "test_patch"],
            "files": dir_files(ag002dir),
            "intended_use": "Hold 449 strong-eval records pending eval-intent confirmation.",
            "expected_exclusion_scope": "RECORD_LEVEL (STRONG_EVAL_RECORD)",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "Trajectories may overlap SWE-rebench tasks.",
            "required_human_confirmation": True,
        },
        {
            "evaluation_id": "EVAL-006",
            "name": "SWE-agent trajectories (AG-003) eval-shaped records",
            "type": "Agent trajectory eval candidate",
            "confidence": "PROBABLE",
            "status": "HOLD_FOR_EVAL_REVIEW",
            "source_dataset": "MINK-AG-003",
            "task_count": strong_by.get("MINK-AG-003", 0),
            "fields": ["instance_id", "target patch", "eval_logs"],
            "files": dir_files(ag003dir),
            "intended_use": "Hold 55 strong-eval records pending eval-intent confirmation.",
            "expected_exclusion_scope": "RECORD_LEVEL (STRONG_EVAL_RECORD)",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "Reference patches and eval logs present.",
            "required_human_confirmation": True,
        },
        {
            "evaluation_id": "EVAL-007",
            "name": "Reserved strong-eval SHA hold-list (all datasets)",
            "type": "Hash-only contamination reservation",
            "confidence": "CONFIRMED_RECORD_SET",
            "status": "HOLD_FOR_EVAL_REVIEW",
            "source_dataset": "ALL",
            "task_count": sum(strong_by.values()),
            "fields": ["record_id", "original_sha256", "indicators"],
            "files": [file_entry(os.path.join(OLD, "BENCHMARK_EXCLUSION_MANIFEST.csv"))],
            "intended_use": "Never train on these records; seed decontamination reservation set.",
            "expected_exclusion_scope": "RECORD_LEVEL (STRONG_EVAL_RECORD)",
            "authorization": "HUMAN_REQUIRED (A-07)",
            "confidence_note": "Hash-only; contains no prompts/answers, so it is a reservation set, not a suite.",
            "required_human_confirmation": True,
        },
    ]

    internal = [
        {"path": r"D:\code\mink\mink_architecture_redesign\benchmarks", "status": "INTERNAL_ENGINEERING_NOT_HELDOUT"},
        {"path": r"D:\code\mink\mink_cpr_audit\benchmark.py", "status": "INTERNAL_ENGINEERING_NOT_HELDOUT"},
        {"path": r"D:\code\mink\mink_final_validation\benchmarks", "status": "INTERNAL_ENGINEERING_NOT_HELDOUT"},
        {"path": r"D:\code\mink\mink_hybrid_validation\benchmarks", "status": "INTERNAL_ENGINEERING_NOT_HELDOUT"},
        {"path": r"D:\code\mink\tokenizer\benchmarks", "status": "SYNTHETIC_TOKENIZER_BENCHMARK"},
        {"path": r"D:\code\mink\tokenizer\d\tests", "status": "INTERNAL_UNIT_TEST"},
        {"path": r"D:\mink_research\tokenizer_finalization_20261205\benchmark_harness.py", "status": "SYNTHETIC_FIXTURE_BENCHMARK"},
        {"path": r"D:\mink_research\tokenizer_finalization_20261205\correctness_harness.py", "status": "SYNTHETIC_FIXTURE_CORRECTNESS"},
        {"path": r"D:\mink_mission_staging\scripts", "status": "PIPELINE_ENGINEERING_TEST"},
    ]

    manifest = {
        "schema": "mink_evaluation_manifest/1",
        "generated_utc": "2026-12-06T00:00:00Z",
        "status": "PROVISIONAL_PENDING_HUMAN_APPROVAL",
        "authoritative": False,
        "canonical_manifest_exists": False,
        "approval_id": "A-07",
        "note": ("No canonical MINK evaluation manifest exists. This provisional manifest "
                 "reserves the strongest evidence-backed eval-shaped assets and the full "
                 "strong-eval record hold-list. It is not authoritative until the project "
                 "owner confirms intended held-out scope."),
        "corpus": {"datasets": 42, "records": 6973883, "strong_eval_records": sum(strong_by.values()),
                   "benchmark_marker_records": bench_counts.get("BENCHMARK_MENTION", 0),
                   "strong_eval_by_dataset": strong_by},
        "suites": suites,
        "internal_engineering_benchmarks": internal,
        "matching_methods_available": ["exact_sha256", "record_hash_hold_list", "benchmark_marker_substring"],
        "matching_methods_blocked": ["normalized_text", "task_id_join", "reference_solution", "near_duplicate", "semantic"],
        "blocked_reason": "No canonical tasks/answers/splits were supplied, so exact task-level decontamination cannot be certified.",
    }
    os.makedirs(os.path.join(W, "evaluation"), exist_ok=True)
    with open(os.path.join(W, "evaluation", "MINK_EVALUATION_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    inv_rows = []
    for s in suites:
        inv_rows.append({
            "evaluation_id": s["evaluation_id"], "name": s["name"], "type": s["type"],
            "source_dataset": s["source_dataset"], "confidence": s["confidence"],
            "status": s["status"], "task_count": s["task_count"] if s["task_count"] is not None else "",
            "primary_file": s["files"][0]["path"] if s["files"] else "",
            "primary_bytes": s["files"][0]["bytes"] if s["files"] else "",
            "primary_sha256": (s["files"][0]["sha256"] or s["files"][0]["hash_note"] or "") if s["files"] else "",
            "required_human_confirmation": s["required_human_confirmation"],
        })
    for i in internal:
        inv_rows.append({"evaluation_id": "INTERNAL", "name": os.path.basename(i["path"]),
                         "type": i["status"], "source_dataset": "", "confidence": "N/A",
                         "status": "NOT_HELDOUT", "task_count": "", "primary_file": i["path"],
                         "primary_bytes": "", "primary_sha256": "", "required_human_confirmation": False})
    with open(os.path.join(W, "evaluation", "EVALUATION_SOURCE_INVENTORY.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0]))
        w.writeheader()
        w.writerows(inv_rows)

    # Contamination manifest = full-corpus strong-eval hold list (complete census).
    src = os.path.join(OLD, "BENCHMARK_EXCLUSION_MANIFEST.csv")
    shutil.copy2(src, os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv"))
    shutil.copy2(src, os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv"))

    print(json.dumps({
        "status": manifest["status"],
        "suites": len(suites),
        "strong_eval_records": manifest["corpus"]["strong_eval_records"],
        "benchmark_marker_records": manifest["corpus"]["benchmark_marker_records"],
        "internal_benchmarks": len(internal),
        "confirmed": sum(1 for s in suites if s["confidence"].startswith("CONFIRMED")),
        "probable": sum(1 for s in suites if s["confidence"] == "PROBABLE"),
    }, indent=2))


if __name__ == "__main__":
    main()

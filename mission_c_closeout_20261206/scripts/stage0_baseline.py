"""Stage 0: record the authoritative handoff and immutable baseline.

Read-only with respect to all protected assets. Writes only under the isolated
closeout workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
DELIV = os.path.join(STAGING, "deliverables")
FACTS = os.path.join(STAGING, "audit", "final_facts.json")
OUT = os.path.join(ROOT, "audit", "stage0_baseline.json")
TOKENIZER = r"D:\code\mink\tokenizer"
MODEL = r"D:\code\mink\mink_final_validation\src\gqa_model.py"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd(args, cwd=None):
    p = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
    return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}


def main() -> int:
    facts = json.load(open(FACTS, encoding="utf-8"))
    deliverables = {}
    mismatches = []
    for name, rec in facts.get("deliverables", {}).items():
        p = os.path.join(DELIV, name)
        if not os.path.exists(p):
            mismatches.append({"file": name, "problem": "missing"})
            continue
        got = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
        deliverables[name] = got
        if got["bytes"] != rec["bytes"] or got["sha256"] != rec["sha256"]:
            mismatches.append({"file": name, "expected": rec, "actual": got})

    clean = []
    clean_dir = os.path.join(STAGING, "clean")
    for name in sorted(os.listdir(clean_dir)):
        p = os.path.join(clean_dir, name)
        if os.path.isfile(p):
            clean.append({"name": name, "bytes": os.path.getsize(p),
                          "sha256": sha256_file(p)})
    raw_dirs = sorted(d for d in os.listdir(os.path.join(STAGING, "raw"))
                      if os.path.isdir(os.path.join(STAGING, "raw", d)))

    tokenizer_git = cmd(["git", "-C", r"D:\code\mink", "status", "--short", "--branch"])
    tokenizer_head = cmd(["git", "-C", r"D:\code\mink", "rev-parse", "HEAD"])
    tokenizer_branch = cmd(["git", "-C", r"D:\code\mink", "branch", "--show-current"])
    tokenizer_files = {}
    for rel in ("README.md", "configs/vocabulary/model_integration_contract.json"):
        p = os.path.join(TOKENIZER, rel)
        if os.path.isfile(p):
            tokenizer_files[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    for rel in ("bpe.py", "bpe_fast.py", "unigram.py", "unigram_fast.py",
                "serialization.py", "training.py"):
        p = os.path.join(TOKENIZER, "src", "mink_tokenizer", rel)
        if os.path.isfile(p):
            tokenizer_files[f"src/mink_tokenizer/{rel}"] = {
                "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    model = {"path": MODEL, "bytes": os.path.getsize(MODEL), "sha256": sha256_file(MODEL)} \
        if os.path.isfile(MODEL) else None

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workspace": ROOT,
        "staging": STAGING,
        "handoff_report": os.path.join(DELIV, "MINK_MISSION_FINAL_REPORT.md"),
        "handoff_facts": FACTS,
        "handoff_verdict": "CONTENT INTEGRITY VERIFIED - TRAINING BLOCKED (PHASE G)",
        "handoff_deliverables": deliverables,
        "handoff_hash_mismatches": mismatches,
        "production_clean": {
            "files": len(clean),
            "bytes": sum(x["bytes"] for x in clean),
            "sha256": clean,
        },
        "raw_dataset_directories": len(raw_dirs),
        "raw_dataset_ids": raw_dirs,
        "tokenizer_git": {
            "head": tokenizer_head,
            "branch": tokenizer_branch,
            "status": tokenizer_git,
            "note": "Working tree intentionally dirty before closeout; not modified by this mission.",
        },
        "tokenizer_source_hashes": tokenizer_files,
        "model_source": model,
        "protected_assets_declared": [
            "raw datasets", "production clean outputs", "recovery snapshot",
            "production SQLite trio", "checkpoints", "original final reports",
            "original finalizer and validator", "original tokenizer tree",
            "production GQA implementation", "Problem 3 results",
        ],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")
    print(json.dumps({
        "ok": not mismatches,
        "deliverables": len(deliverables),
        "hash_mismatches": len(mismatches),
        "clean_files": len(clean),
        "clean_bytes": payload["production_clean"]["bytes"],
        "raw_dataset_directories": len(raw_dirs),
        "tokenizer_head": tokenizer_head.get("stdout"),
        "out": OUT,
    }, indent=2))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())

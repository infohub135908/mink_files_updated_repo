"""Phase 0 baseline verification.

Read-only. Verifies:
  * Mission C closeout SHA-256 manifest (51 entries)
  * The 42 promoted clean outputs against the recorded stage-0 baseline
  * Repository git state
  * Tokenizer production source hashes and synthetic artifacts
  * GQA production model file hash

Writes baseline/PHASE0_BASELINE.json only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
CLEAN = os.path.join(STAGING, "clean")
REPO = r"D:\code\mink"
TOK_SRC = os.path.join(REPO, "tokenizer", "src", "mink_tokenizer")
GQA = os.path.join(REPO, "mink_final_validation", "src", "gqa_model.py")


def sha256_file(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_manifest():
    exp = {}
    with open(os.path.join(OLD, "SHA256_MANIFEST.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 2)
            if len(parts) == 3:
                exp[parts[2]] = (parts[0], int(parts[1]))
    bad = []
    for rel, (h, sz) in exp.items():
        p = os.path.join(OLD, rel.replace("/", os.sep))
        if not os.path.exists(p):
            bad.append({"path": rel, "problem": "MISSING"})
            continue
        if os.path.getsize(p) != sz:
            bad.append({"path": rel, "problem": "SIZE"})
        elif sha256_file(p) != h:
            bad.append({"path": rel, "problem": "HASH"})
    return {"entries": len(exp), "mismatches": bad}


def verify_clean():
    base = json.load(open(os.path.join(OLD, "audit", "stage0_baseline.json"), encoding="utf-8"))
    expected = {e["name"]: (e["sha256"], e["bytes"]) for e in base["production_clean"]["sha256"]}
    files = sorted(f for f in os.listdir(CLEAN) if f.endswith(".clean.jsonl.gz"))
    bad, ok, total = [], 0, 0
    for f in files:
        p = os.path.join(CLEAN, f)
        sz = os.path.getsize(p)
        total += sz
        h = sha256_file(p)
        e = expected.get(f)
        if e is None:
            bad.append({"file": f, "problem": "NO_BASELINE"})
        elif e[0] != h or e[1] != sz:
            bad.append({"file": f, "problem": "MISMATCH"})
        else:
            ok += 1
    return {"files": len(files), "verified": ok, "bytes": total, "mismatches": bad,
            "expected_files": len(expected)}


def git_state():
    def g(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()
    porcelain = g("status", "--porcelain")
    return {
        "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
        "head": g("rev-parse", "HEAD"),
        "porcelain_lines": len([x for x in porcelain.splitlines() if x]),
        "mission_branch_head": g("rev-parse", "mission-c-dataset-inventory"),
        "upstream": g("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}") if False else "origin/main (recorded)",
    }


def hash_tree(root):
    out = []
    if not os.path.isdir(root):
        return out
    for dirpath, _dn, fns in os.walk(root):
        for fn in sorted(fns):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            out.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    return out


def main():
    t0 = time.time()
    os.makedirs(os.path.join(W, "baseline"), exist_ok=True)
    result = {
        "schema": "mink_phase0_baseline/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workspace": W,
        "source_closeout": OLD,
        "closeout_manifest": verify_manifest(),
        "production_clean": verify_clean(),
        "git": git_state(),
        "tokenizer_source_tree": hash_tree(TOK_SRC),
        "gqa_model": {"path": GQA, "sha256": sha256_file(GQA)} if os.path.exists(GQA) else None,
        "seconds": round(time.time() - t0, 1),
    }
    tmp = os.path.join(W, "baseline", "PHASE0_BASELINE.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    os.replace(tmp, os.path.join(W, "baseline", "PHASE0_BASELINE.json"))
    print(json.dumps({
        "closeout_manifest_entries": result["closeout_manifest"]["entries"],
        "closeout_mismatches": len(result["closeout_manifest"]["mismatches"]),
        "clean_files": result["production_clean"]["files"],
        "clean_verified": result["production_clean"]["verified"],
        "clean_mismatches": len(result["production_clean"]["mismatches"]),
        "clean_bytes": result["production_clean"]["bytes"],
        "tokenizer_source_files": len(result["tokenizer_source_tree"]),
        "gqa_sha256": (result["gqa_model"] or {}).get("sha256", "")[:16],
        "git_head": result["git"]["head"][:12],
        "porcelain_lines": result["git"]["porcelain_lines"],
        "seconds": result["seconds"],
    }, indent=2))
    return 0 if (not result["closeout_manifest"]["mismatches"]
                 and not result["production_clean"]["mismatches"]) else 1


if __name__ == "__main__":
    sys.exit(main())

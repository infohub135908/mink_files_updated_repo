"""Record immutable inputs and verify the production checkout was untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

PHASE = Path(__file__).resolve().parents[1]
RESEARCH = PHASE.parents[0]
PRODUCTION = Path(r"D:\code\mink")
INPUTS = [RESEARCH / "phase_ix", RESEARCH / "src"]

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()

def main() -> None:
    manifest = {str(p.relative_to(RESEARCH)): digest(p) for root in INPUTS for p in root.rglob("*.py")}
    env = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda_available": torch.cuda.is_available()}
    git = subprocess.run(["git", "-C", str(PRODUCTION), "status", "--porcelain=v1"], text=True, capture_output=True, check=True).stdout
    head = subprocess.run(["git", "-C", str(PRODUCTION), "rev-parse", "HEAD"], text=True, capture_output=True, check=True).stdout.strip()
    (PHASE / "input_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (PHASE / "environment_report.json").write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")
    (PHASE / "experiments" / "manifests" / "production_baseline.json").write_text(json.dumps({"head": head, "status": git}, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(manifest), "head": head, "dirty_entries": len(git.splitlines())}))

if __name__ == "__main__":
    main()

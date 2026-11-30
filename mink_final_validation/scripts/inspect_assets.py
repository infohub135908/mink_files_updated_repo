"""Read-only bounded discovery of possible tokenizer, corpus, and trainer assets.

Discovery confirms files that exist, but never infers that they belong to MINK
from their filename.  MINK provenance must be established separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXCLUDED = {".git", "node_modules", ".venv", "venv", "__pycache__", "AppData", "Temp", "tmp"}
TOKENIZER_NAMES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"}
DATASET_SUFFIXES = {".parquet", ".jsonl", ".arrow", ".bin", ".idx", ".tfrecord", ".tar", ".zst", ".gz", ".sqlite"}
SOURCE_WORDS = ("train", "trainer", "dataloader", "dataset", "preprocess", "tokenizer", "schedule", "optimizer", "checkpoint")


def kind_for(path: Path) -> str | None:
    lower = path.name.lower()
    if lower in TOKENIZER_NAMES or path.suffix.lower() == ".model":
        return "tokenizer_candidate"
    if path.suffix.lower() in DATASET_SUFFIXES or any(word in lower for word in ("manifest", "dedup", "token_count", "corpus")):
        return "dataset_or_metadata_candidate"
    if path.suffix.lower() in {".py", ".yaml", ".yml", ".toml", ".json"} and any(word in lower for word in SOURCE_WORDS):
        return "training_system_candidate"
    return None


def scan(root: Path, limit: int) -> list[dict]:
    found: list[dict] = []
    for path in root.rglob("*"):
        if any(part in EXCLUDED for part in path.parts) or not path.is_file():
            continue
        kind = kind_for(path)
        if kind is None:
            continue
        stat = path.stat()
        found.append({
            "path": str(path), "kind": kind, "classification": "CONFIRMED_ASSET",
            "bytes": stat.st_size, "suffix": path.suffix.lower(),
            "mink_relationship": "UNVERIFIED",
            "evidence": "file exists in bounded scan; filename/format alone do not establish MINK provenance",
        })
        if len(found) >= limit:
            break
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path, help="bounded project-related roots only")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = {"tool": "inspect_assets.py", "read_only": True, "roots": [], "assets": []}
    for root in args.roots:
        if not root.is_dir():
            manifest["roots"].append({"path": str(root), "classification": "MISSING"})
            continue
        assets = scan(root, args.limit)
        manifest["roots"].append({"path": str(root), "classification": "SCANNED", "candidate_count": len(assets)})
        manifest["assets"].extend(assets)
    payload = json.dumps(manifest, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

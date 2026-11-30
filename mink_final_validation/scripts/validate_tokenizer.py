"""Metadata-only tokenizer audit; never substitutes or retrains a tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"}
EXCLUDED = {".git", "node_modules", ".venv", "venv", "__pycache__"}


def vocab_size(payload: object) -> int | None:
    if not isinstance(payload, dict):
        return None
    model = payload.get("model", payload)
    if isinstance(model, dict) and isinstance(model.get("vocab"), dict):
        return len(model["vocab"])
    if isinstance(payload.get("vocab"), dict):
        return len(payload["vocab"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    matches = [p for p in args.root.rglob("*") if p.is_file() and p.name.lower() in NAMES and not any(x in EXCLUDED for x in p.parts)]
    report = {"root": str(args.root), "status": "MISSING" if not matches else "CANDIDATES_FOUND", "tokenizers": []}
    for path in matches:
        entry = {"path": str(path), "bytes": path.stat().st_size, "classification": "UNCERTAIN"}
        if path.suffix == ".json":
            try:
                entry["vocab_size"] = vocab_size(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                entry["metadata_error"] = type(exc).__name__
        report["tokenizers"].append(entry)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

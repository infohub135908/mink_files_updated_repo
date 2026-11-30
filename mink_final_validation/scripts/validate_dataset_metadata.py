"""Bounded JSONL metadata validation without printing corpus records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect_jsonl(path: Path, sample_limit: int) -> dict:
    schemas: set[tuple[str, ...]] = set()
    malformed = empty = sampled = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                empty += 1
                continue
            if sampled >= sample_limit:
                break
            sampled += 1
            try:
                value = json.loads(line)
                schemas.add(tuple(sorted(value)) if isinstance(value, dict) else (type(value).__name__,))
            except json.JSONDecodeError:
                malformed += 1
    return {"path": str(path), "bytes": path.stat().st_size, "sampled_records": sampled,
            "empty_lines_before_limit": empty, "malformed_records": malformed,
            "schemas": [list(schema) for schema in sorted(schemas)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--sample-limit", type=int, default=100)
    args = parser.parse_args()
    results = []
    for path in args.paths:
        if not path.is_file():
            results.append({"path": str(path), "classification": "MISSING"})
        elif path.suffix.lower() != ".jsonl":
            results.append({"path": str(path), "classification": "UNSUPPORTED_FORMAT", "bytes": path.stat().st_size})
        else:
            result = inspect_jsonl(path, args.sample_limit)
            result["classification"] = "CONFIRMED_ASSET"
            results.append(result)
    print(json.dumps({"read_only": True, "results": results}, indent=2))


if __name__ == "__main__":
    main()

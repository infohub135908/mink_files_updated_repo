#!/usr/bin/env python3
"""
MICROCORE Revision 7 - Input Inventory Script
Inventories all Revision 6 input files with hashes, parse status, and metadata.
"""

import os
import hashlib
import csv
import json
from pathlib import Path
from datetime import datetime

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def parse_csv_info(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            rows = sum(1 for _ in reader)
        return True, rows, header
    except Exception as e:
        return False, 0, str(e)

def parse_md_info(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return True, len(lines), None
    except Exception as e:
        return False, 0, str(e)

def parse_json_info(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return True, len(data), f"list[{len(data)}]"
        elif isinstance(data, dict):
            return True, len(data), f"dict[{len(data)} keys]"
        return True, 1, "json"
    except Exception as e:
        return False, 0, str(e)

def main():
    input_dir = Path("D:/code/microcore")
    output_dir = Path("D:/code/microcore/MICROCORE_REVISION_7")
    output_dir.mkdir(exist_ok=True)

    # File patterns to include
    patterns = ["*.csv", "*.md", "*.json", "*.jsonl"]
    exclude_dirs = {"MICROCORE_EXPERIMENT_SUITE", "MICROCORE_REVISION_7", "__pycache__", ".git"}

    files = []
    for pattern in patterns:
        for path in input_dir.rglob(pattern):
            if any(excl in path.parts for excl in exclude_dirs):
                continue
            if path.name == "inventory.ps1" or path.name == "gen_sha256.ps1":
                continue
            files.append(path)

    # Sort for consistent output
    files.sort()

    inventory = []
    for path in files:
        rel_path = path.relative_to(input_dir)
        size = path.stat().st_size
        sha = sha256_file(path)

        if path.suffix == '.csv':
            ok, count, header = parse_csv_info(path)
            main_contents = f"CSV with {count} data rows + header" if ok else f"Parse failed: {header}"
        elif path.suffix == '.md':
            ok, count, _ = parse_md_info(path)
            main_contents = f"Markdown with {count} lines" if ok else f"Parse failed"
        elif path.suffix in ('.json', '.jsonl'):
            ok, count, typ = parse_json_info(path)
            main_contents = f"JSON {typ}" if ok else f"Parse failed: {typ}"
        else:
            ok, count, main_contents = True, 0, "Unknown format"

        is_original = "MICROCORE_EXPERIMENT_SUITE" not in str(path) and "inventory.ps1" not in str(path) and "gen_sha256.ps1" not in str(path)

        inventory.append({
            'path': str(path),
            'filename': path.name,
            'format': path.suffix[1:].upper(),
            'size_bytes': size,
            'sha256': sha,
            'parse_status': 'success' if ok else 'failed',
            'rows_or_lines': count,
            'main_contents': main_contents,
            'is_original_input': is_original
        })

    # Write inventory CSV
    out_csv = output_dir / "input_inventory.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=inventory[0].keys())
        writer.writeheader()
        writer.writerows(inventory)

    print(f"Inventory written to {out_csv} ({len(inventory)} files)")

if __name__ == "__main__":
    main()
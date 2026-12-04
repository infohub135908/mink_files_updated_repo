#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Input Inventory Script
Portable, handles CSV, JSON, JSONL, Markdown. No hardcoded paths.
"""

import os
import hashlib
import csv
import json
from pathlib import Path
import argparse

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def parse_csv_info(path):
    try:
        with open(path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return False, 0, None, "empty file"
            rows = sum(1 for _ in reader)
        return True, rows, header, None
    except Exception as e:
        return False, 0, None, str(e)

def parse_jsonl_info(path):
    """Read JSONL line by line, report malformed lines."""
    total = 0
    valid = 0
    errors = []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    json.loads(line)
                    valid += 1
                except json.JSONDecodeError as e:
                    errors.append(f"line {i}: {e}")
        return True, valid, total, errors
    except Exception as e:
        return False, 0, 0, [str(e)]

def parse_json_info(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            return True, len(data), f"list[{len(data)}]", None
        elif isinstance(data, dict):
            return True, len(data), f"dict[{len(data)} keys]", None
        return True, 1, "json", None
    except Exception as e:
        return False, 0, "json", str(e)

def parse_md_info(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return True, len(lines), None
    except Exception as e:
        return False, 0, str(e)

def main():
    parser = argparse.ArgumentParser(description="Inventory input files")
    parser.add_argument("--input-dir", default=".", help="Directory to scan")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    parser.add_argument("--exclude", nargs="*", default=[".git", "__pycache__", "node_modules", ".venv", "venv"], help="Directories to exclude")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    exclude_dirs = set(args.exclude)
    patterns = ["*.csv", "*.md", "*.json", "*.jsonl", "*.py", "*.ps1"]

    files = []
    for pattern in patterns:
        for path in input_dir.rglob(pattern):
            if any(excl in path.parts for excl in exclude_dirs):
                continue
            if path.name == "SHA256SUMS.txt":
                continue
            files.append(path)

    files.sort()

    inventory = []
    for path in files:
        rel_path = path.relative_to(input_dir)
        size = path.stat().st_size
        sha = sha256_file(path)

        if path.suffix == '.csv':
            ok, count, header, err = parse_csv_info(path)
            main_contents = f"CSV with {count} data rows" if ok else f"Parse failed: {err}"
            parse_status = 'success' if ok else 'failed'
        elif path.suffix == '.md':
            ok, count, err = parse_md_info(path)
            main_contents = f"Markdown with {count} lines" if ok else f"Parse failed: {err}"
            parse_status = 'success' if ok else 'failed'
        elif path.suffix == '.jsonl':
            ok, valid, total, errors = parse_jsonl_info(path)
            main_contents = f"JSONL: {valid}/{total} valid records" if ok else f"Parse failed: {errors}"
            parse_status = 'success' if ok and not errors else ('partial' if ok else 'failed')
            count = valid
        elif path.suffix == '.json':
            ok, count, typ, err = parse_json_info(path)
            main_contents = f"JSON {typ}" if ok else f"Parse failed: {err}"
            parse_status = 'success' if ok else 'failed'
        else:
            ok, count, main_contents, parse_status = True, 0, "Unknown format", 'success'

        inventory.append({
            'relative_path': str(rel_path),
            'filename': path.name,
            'format': path.suffix[1:].upper() if path.suffix else 'UNKNOWN',
            'size_bytes': size,
            'sha256': sha,
            'parse_status': parse_status,
            'rows_or_lines': count,
            'main_contents': main_contents,
        })

    out_csv = output_dir / "input_inventory.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=inventory[0].keys() if inventory else [], quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(inventory)

    print(f"Inventory written to {out_csv} ({len(inventory)} files)")

if __name__ == "__main__":
    main()
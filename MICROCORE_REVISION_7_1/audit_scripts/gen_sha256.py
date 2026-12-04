#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Recursive SHA256 Checksum Generator
Hashes all files recursively (including nested scripts), excludes SHA256SUMS.txt itself.
Deterministic relative paths.
"""

import hashlib
import os
from pathlib import Path
import argparse

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description="Generate recursive SHA256 checksums")
    parser.add_argument("--root", default=".", help="Root directory to hash")
    parser.add_argument("--output", default="SHA256SUMS.txt", help="Output checksum file")
    parser.add_argument("--exclude", nargs="*", default=["SHA256SUMS.txt", ".git"], help="Files/dirs to exclude")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_path = Path(args.output).resolve()
    exclude = set(args.exclude)

    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Skip excluded directories
        dirnames[:] = [d for d in dirnames if d not in exclude]
        for fn in filenames:
            if fn in exclude:
                continue
            full = Path(dirpath) / fn
            rel = full.relative_to(root)
            files.append((rel, full))

    files.sort(key=lambda x: str(x[0]))

    lines = []
    for rel, full in files:
        h = sha256_file(full)
        # Use forward slashes for portability
        rel_str = str(rel).replace(os.sep, '/')
        lines.append(f"{h}  {rel_str}")

    with open(output_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"Generated {len(lines)} checksums in {output_path}")

    # Verify
    print("Verifying checksums...")
    errors = 0
    with open(output_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('  ', 1)
            if len(parts) != 2:
                print(f"  MALFORMED: {line}")
                errors += 1
                continue
            expected_hash, rel_path = parts
            full = root / rel_path.replace('/', os.sep)
            if not full.exists():
                print(f"  MISSING: {rel_path}")
                errors += 1
                continue
            actual = sha256_file(full)
            if actual != expected_hash:
                print(f"  MISMATCH: {rel_path}")
                errors += 1
    if errors == 0:
        print("  All checksums verified.")
    else:
        print(f"  {errors} errors found.")

if __name__ == "__main__":
    main()
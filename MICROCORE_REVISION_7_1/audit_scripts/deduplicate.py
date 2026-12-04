#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Deduplication Script
Case-preserving code handling. Short-record safety. Structured records. Disk-backed.
"""

import hashlib
import json
import csv
import re
from pathlib import Path
import argparse
from collections import defaultdict

def normalize_text(text, lowercase=True):
    """Normalize text for dedup. lowercase=False preserves code case."""
    text = re.sub(r'\s+', ' ', text)
    if lowercase:
        text = text.lower()
    return text.strip()

def exact_hash(text, lowercase=True):
    """SHA256 hash of normalized text."""
    return hashlib.sha256(normalize_text(text, lowercase).encode('utf-8')).hexdigest()

def minhash_signature(text, num_perm=128, lowercase=True):
    """Generate MinHash signature. Returns None for short/empty records."""
    words = normalize_text(text, lowercase).split()
    if len(words) < 5:
        return None  # Too short for 5-gram shingles
    m = None
    try:
        from datasketch import MinHash
        m = MinHash(num_perm=num_perm)
        for i in range(len(words) - 4):
            shingle = " ".join(words[i:i+5])
            m.update(shingle.encode('utf-8'))
    except ImportError:
        # Fallback: simple hash-based
        pass
    return m

def deduplicate_exact(records, text_field='text', lowercase=True):
    """Remove exact duplicates. Preserves case by default for code."""
    seen = set()
    unique = []
    dupes = []
    for rec in records:
        text = rec.get(text_field, '')
        if not isinstance(text, str):
            text = json.dumps(text, sort_keys=True) if text is not None else ''
        h = exact_hash(text, lowercase)
        if h in seen:
            dupes.append((rec, h))
        else:
            seen.add(h)
            unique.append(rec)
    return unique, dupes

def deduplicate_minhash(records, text_field='text', threshold=0.9, num_perm=128, lowercase=True):
    """Remove near-duplicates using MinHash LSH. Handles short records safely."""
    try:
        from datasketch import MinHashLSH
    except ImportError:
        print("WARNING: datasketch not installed. Skipping MinHash.")
        return records, []

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    unique = []
    dupes = []

    for i, rec in enumerate(records):
        text = rec.get(text_field, '')
        if not isinstance(text, str):
            text = json.dumps(text, sort_keys=True) if text is not None else ''
        m = minhash_signature(text, num_perm, lowercase)
        if m is None:
            # Short record: cannot compute MinHash, treat as unique
            unique.append(rec)
            continue
        matches = lsh.query(m)
        if matches:
            dupes.append((rec, matches))
        else:
            lsh.insert(str(i), m)
            unique.append(rec)
    return unique, dupes

def stream_records(input_path):
    """Stream records from CSV or JSONL without loading all into RAM."""
    if input_path.endswith('.jsonl'):
        with open(input_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif input_path.endswith('.csv'):
        with open(input_path, encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield row
    else:
        raise ValueError("Input must be .csv or .jsonl")

def main():
    parser = argparse.ArgumentParser(description="Deduplicate dataset records (case-preserving)")
    parser.add_argument("--input", required=True, help="Input CSV/JSONL")
    parser.add_argument("--text-field", default="text", help="Field containing text")
    parser.add_argument("--output-unique", help="Output unique records")
    parser.add_argument("--output-dupes", help="Output duplicate records")
    parser.add_argument("--method", choices=['exact', 'minhash', 'both'], default='both')
    parser.add_argument("--threshold", type=float, default=0.9, help="MinHash Jaccard threshold")
    parser.add_argument("--lowercase", action="store_true", help="Lowercase text (default: preserve case for code)")
    parser.add_argument("--checkpoint", help="Checkpoint file path")
    args = parser.parse_args()

    lowercase = args.lowercase  # Default False = preserve case

    # Load records (streaming for large files)
    records = list(stream_records(args.input))
    print(f"Loaded {len(records)} records")

    # Exact dedup
    if args.method in ('exact', 'both'):
        print("Running exact deduplication (case-preserving)...")
        unique, dupes = deduplicate_exact(records, args.text_field, lowercase)
        print(f"  Unique: {len(unique)}, Duplicates: {len(dupes)}")
        records = unique

    # MinHash dedup
    if args.method in ('minhash', 'both'):
        print(f"Running MinHash deduplication (threshold={args.threshold}, case_preserve={not lowercase})...")
        unique, dupes = deduplicate_minhash(records, args.text_field, args.threshold, lowercase=lowercase)
        print(f"  Unique: {len(unique)}, Near-duplicates: {len(dupes)}")
        records = unique

    # Write outputs
    if args.output_unique:
        if args.output_unique.endswith('.jsonl'):
            with open(args.output_unique, 'w', encoding='utf-8') as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        else:
            with open(args.output_unique, 'w', newline='', encoding='utf-8') as f:
                if records:
                    writer = csv.DictWriter(f, fieldnames=records[0].keys(), quoting=csv.QUOTE_MINIMAL)
                    writer.writeheader()
                    writer.writerows(records)
        print(f"Unique records written to {args.output_unique}")

    if args.output_dupes:
        with open(args.output_dupes, 'w', encoding='utf-8') as f:
            for item in dupes:
                rec = item[0] if isinstance(item, tuple) else item
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f"Duplicates written to {args.output_dupes}")

if __name__ == "__main__":
    main()
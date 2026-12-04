#!/usr/bin/env python3
"""
MICROCORE Revision 7 - Deduplication Script
Implements exact hash and MinHash near-deduplication.
"""

import hashlib
import xxhash
from datasketch import MinHash, MinHashLSH
import csv
import json
from pathlib import Path
import argparse

def normalize_text(text):
    """Normalize text for dedup: lowercase, collapse whitespace."""
    import re
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def exact_hash(text):
    """SHA256 hash of normalized text."""
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()

def minhash_signature(text, num_perm=128):
    """Generate MinHash signature for text."""
    m = MinHash(num_perm=num_perm)
    # Use word-level shingles
    words = normalize_text(text).split()
    for i in range(len(words) - 4):
        shingle = " ".join(words[i:i+5])
        m.update(shingle.encode())
    return m

def deduplicate_exact(records, text_field='text'):
    """Remove exact duplicates."""
    seen = set()
    unique = []
    dupes = []
    for rec in records:
        h = exact_hash(rec[text_field])
        if h in seen:
            dupes.append(rec)
        else:
            seen.add(h)
            unique.append(rec)
    return unique, dupes

def deduplicate_minhash(records, text_field='text', threshold=0.9, num_perm=128):
    """Remove near-duplicates using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    unique = []
    dupes = []

    for i, rec in enumerate(records):
        m = minhash_signature(rec[text_field], num_perm)
        # Check for near-duplicates
        matches = lsh.query(m)
        if matches:
            dupes.append((rec, matches))
        else:
            lsh.insert(str(i), m)
            unique.append(rec)
    return unique, dupes

def main():
    parser = argparse.ArgumentParser(description="Deduplicate dataset records")
    parser.add_argument("--input", required=True, help="Input CSV/JSONL with text field")
    parser.add_argument("--text-field", default="text", help="Field containing text")
    parser.add_argument("--output-unique", help="Output unique records")
    parser.add_argument("--output-dupes", help="Output duplicate records")
    parser.add_argument("--method", choices=['exact', 'minhash', 'both'], default='both')
    parser.add_argument("--threshold", type=float, default=0.9, help="MinHash Jaccard threshold")
    args = parser.parse_args()

    # Load records
    records = []
    if args.input.endswith('.jsonl'):
        with open(args.input) as f:
            for line in f:
                records.append(json.loads(line))
    elif args.input.endswith('.csv'):
        with open(args.input) as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(row)
    else:
        raise ValueError("Input must be .csv or .jsonl")

    print(f"Loaded {len(records)} records")

    # Exact dedup
    if args.method in ('exact', 'both'):
        print("Running exact deduplication...")
        unique, dupes = deduplicate_exact(records, args.text_field)
        print(f"  Unique: {len(unique)}, Duplicates: {len(dupes)}")
        records = unique

    # MinHash dedup
    if args.method in ('minhash', 'both'):
        print(f"Running MinHash deduplication (threshold={args.threshold})...")
        unique, dupes = deduplicate_minhash(records, args.text_field, args.threshold)
        print(f"  Unique: {len(unique)}, Near-duplicates: {len(dupes)}")
        records = unique

    # Write outputs
    if args.output_unique:
        if args.output_unique.endswith('.jsonl'):
            with open(args.output_unique, 'w') as f:
                for rec in records:
                    f.write(json.dumps(rec) + '\n')
        else:
            with open(args.output_unique, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
        print(f"Unique records written to {args.output_unique}")

    if args.output_dupes:
        with open(args.output_dupes, 'w') as f:
            for rec in dupes:
                f.write(json.dumps(rec) + '\n')
        print(f"Duplicates written to {args.output_dupes}")

if __name__ == "__main__":
    main()
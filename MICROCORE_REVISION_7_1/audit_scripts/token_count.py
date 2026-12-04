#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Token Counting Script
Structured field extraction, tokenizer reuse, checkpoint/resume support.
"""

import tiktoken
import csv
import json
import hashlib
from pathlib import Path
import argparse
import time

def get_tokenizer(name):
    """Initialize tokenizer once and reuse."""
    return tiktoken.get_encoding(name)

def extract_text_fields(record, fields=None):
    """Extract text from structured record, handling strings, lists, dicts, nulls."""
    if fields is None:
        fields = []
    parts = []
    for field in fields:
        val = record.get(field)
        if val is None:
            continue
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    # Recursively extract string values from dict
                    for v in item.values():
                        if isinstance(v, str):
                            parts.append(v)
                else:
                    parts.append(str(item))
        elif isinstance(val, dict):
            for v in val.values():
                if isinstance(v, str):
                    parts.append(v)
                elif isinstance(v, (list, dict)):
                    parts.append(json.dumps(v))
                else:
                    parts.append(str(v))
        else:
            parts.append(str(val))
    return "\n".join(parts)

def count_tokens(text, enc):
    """Count tokens using pre-initialized encoder."""
    if not text or not text.strip():
        return 0
    return len(enc.encode(text))

def checkpoint_path(output_path):
    return Path(output_path).with_suffix('.checkpoint.json')

def load_checkpoint(cp_path):
    if cp_path.exists():
        with open(cp_path) as f:
            return json.load(f)
    return None

def save_checkpoint(cp_path, data):
    tmp = cp_path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(data, f)
    tmp.replace(cp_path)

def main():
    parser = argparse.ArgumentParser(description="Token count dataset samples (structured)")
    parser.add_argument("--dataset", required=True, help="HF dataset ID")
    parser.add_argument("--config", default=None, help="Dataset config")
    parser.add_argument("--split", default="train", help="Split name")
    parser.add_argument("--sample-size", type=int, default=100, help="Number of samples (0 = full scan)")
    parser.add_argument("--tokenizer", default="cl100k_base", help="Tiktoken encoding name")
    parser.add_argument("--text-fields", nargs="+", default=["text"], help="Fields to count (space-separated)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", help="Output CSV path")
    parser.add_argument("--checkpoint", action="store_true", help="Enable checkpoint/resume")
    parser.add_argument("--full-scan", action="store_true", help="Scan full dataset (no sampling)")
    args = parser.parse_args()

    enc = get_tokenizer(args.tokenizer)
    print(f"Tokenizer: {args.tokenizer} (initialized once)")

    from datasets import load_dataset
    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)

    if not args.full_scan and args.sample_size > 0:
        ds = ds.shuffle(seed=args.seed, buffer_size=10000)
        ds = ds.take(args.sample_size)

    cp_path = checkpoint_path(args.output) if (args.output and args.checkpoint) else None
    cp = load_checkpoint(cp_path) if cp_path else None
    start_idx = cp['last_idx'] + 1 if cp else 0
    total_tokens = cp['total_tokens'] if cp else 0
    results = cp['results'] if cp else []

    print(f"Sampling from {args.dataset} [{args.config}] {args.split} (fields: {args.text_fields})...")

    for i, row in enumerate(ds):
        if i < start_idx:
            continue
        text = extract_text_fields(row, args.text_fields)
        tok = count_tokens(text, enc)
        total_tokens += tok
        results.append({
            'sample_idx': i,
            'record_id': row.get('id', row.get('qid', str(i))),
            'tokens': tok,
            'chars': len(text),
            'fields_counted': ",".join(args.text_fields),
        })

        if cp_path and (i + 1) % 100 == 0:
            save_checkpoint(cp_path, {'last_idx': i, 'total_tokens': total_tokens, 'results': results})
            print(f"  Checkpoint at {i+1} records, {total_tokens:,} tokens")

    mean_tok = total_tokens / len(results) if results else 0
    print(f"Mean tokens/record: {mean_tok:.1f}")
    print(f"Total tokens (sample): {total_tokens:,}")
    print(f"Records processed: {len(results)}")

    if args.output:
        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys() if results else ['sample_idx'])
            writer.writeheader()
            writer.writerows(results)
        print(f"Results written to {args.output}")

    if cp_path and cp_path.exists():
        cp_path.unlink()  # Clean up checkpoint on success

    return {
        'dataset': args.dataset,
        'config': args.config,
        'split': args.split,
        'sample_size': len(results),
        'mean_tokens_per_record': mean_tok,
        'total_sample_tokens': total_tokens,
        'tokenizer': args.tokenizer,
        'fields_counted': args.text_fields,
    }

if __name__ == "__main__":
    main()
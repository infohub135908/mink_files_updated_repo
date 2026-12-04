#!/usr/bin/env python3
"""
MICROCORE Revision 7 - Token Counting Script
Counts tokens using specified tokenizer for dataset samples.
"""

import tiktoken
import csv
import json
from pathlib import Path
from datasets import load_dataset
import argparse

def count_tokens(text, tokenizer_name="cl100k_base"):
    """Count tokens in text using tiktoken."""
    enc = tiktoken.get_encoding(tokenizer_name)
    return len(enc.encode(text))

def sample_dataset(hf_id, config, split, sample_size, seed=42):
    """Stream sample from Hugging Face dataset."""
    ds = load_dataset(hf_id, config, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    return ds.take(sample_size)

def main():
    parser = argparse.ArgumentParser(description="Token count dataset samples")
    parser.add_argument("--dataset", required=True, help="HF dataset ID (e.g., HuggingFaceFW/fineweb-edu)")
    parser.add_argument("--config", default=None, help="Dataset config")
    parser.add_argument("--split", default="train", help="Split name")
    parser.add_argument("--sample-size", type=int, default=100, help="Number of samples")
    parser.add_argument("--tokenizer", default="cl100k_base", help="Tiktoken encoding")
    parser.add_argument("--text-field", default="text", help="Field containing text")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", help="Output CSV path")
    args = parser.parse_args()

    print(f"Sampling {args.sample_size} from {args.dataset} [{args.config}] {args.split}...")

    ds = sample_dataset(args.dataset, args.config, args.split, args.sample_size, args.seed)

    results = []
    total_tokens = 0
    for i, row in enumerate(ds):
        text = row.get(args.text_field, "")
        if isinstance(text, list):
            text = " ".join(str(x) for x in text)
        tok = count_tokens(text, args.tokenizer)
        total_tokens += tok
        results.append({
            'sample_idx': i,
            'tokens': tok,
            'chars': len(text),
            'chars_per_token': len(text) / tok if tok > 0 else 0
        })

    mean_tok = total_tokens / len(results) if results else 0
    print(f"Mean tokens/sample: {mean_tok:.1f}")
    print(f"Total tokens (sample): {total_tokens:,}")

    if args.output:
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"Results written to {args.output}")

    return {
        'dataset': args.dataset,
        'config': args.config,
        'split': args.split,
        'sample_size': len(results),
        'mean_tokens_per_record': mean_tok,
        'total_sample_tokens': total_tokens,
        'tokenizer': args.tokenizer
    }

if __name__ == "__main__":
    main()
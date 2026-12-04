#!/usr/bin/env python3
"""
MICROCORE Revision 7 - Licence Audit Script
Checks dataset licences against allowlist/denylist.
"""

import csv
import json
from pathlib import Path
from datasets import load_dataset
import argparse

ALLOWLIST = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "CC0-1.0", "Public Domain", "CC-BY-4.0", "CC-BY-3.0", "ODC-By"}
DENYLIST = {"CC-BY-SA-3.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA", "GPL", "AGPL", "Research-only", "Non-commercial", "NOASSERTION", "OTHER"}

def check_licence(licence_str):
    """Check licence against allowlist/denylist."""
    licence_str = licence_str.strip()
    
    # Direct match
    if licence_str in ALLOWLIST:
        return "ALLOWED", "Direct match to allowlist"
    if licence_str in DENYLIST:
        return "DENIED", "Direct match to denylist"
    
    # Partial match for common variants
    for allowed in ALLOWLIST:
        if allowed.lower() in licence_str.lower():
            return "ALLOWED", f"Partial match to allowlist: {allowed}"
    for denied in DENYLIST:
        if denied.lower() in licence_str.lower():
            return "DENIED", f"Partial match to denylist: {denied}"
    
    return "UNKNOWN", "Licence not in allowlist or denylist"

def audit_hf_dataset(hf_id):
    """Audit a Hugging Face dataset's licence."""
    try:
        ds = load_dataset(hf_id, streaming=True)
        # Get dataset card info
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info(hf_id)
        
        licence = info.cardData.get('license', 'UNKNOWN') if info.cardData else 'UNKNOWN'
        tags = info.tags or []
        
        return {
            'dataset_id': hf_id,
            'licence': licence,
            'tags': tags,
            'status': 'success'
        }
    except Exception as e:
        return {
            'dataset_id': hf_id,
            'licence': 'ERROR',
            'error': str(e),
            'status': 'failed'
        }

def main():
    parser = argparse.ArgumentParser(description="Audit dataset licences")
    parser.add_argument("--input", help="CSV with dataset_id, canonical_name, canonical_url columns")
    parser.add_argument("--output", help="Output audit CSV")
    parser.add_argument("--dataset", help="Single HF dataset ID to audit")
    args = parser.parse_args()

    results = []

    if args.dataset:
        datasets = [args.dataset]
    elif args.input:
        with open(args.input) as f:
            reader = csv.DictReader(f)
            datasets = [row.get('canonical_url', '').replace('https://huggingface.co/datasets/', '') for row in reader]
    else:
        parser.error("Either --input or --dataset required")

    for hf_id in datasets:
        if not hf_id:
            continue
        print(f"Auditing {hf_id}...")
        info = audit_hf_dataset(hf_id)
        verdict, reason = check_licence(info['licence'])
        info['verdict'] = verdict
        info['reason'] = reason
        results.append(info)

    # Write output
    if args.output:
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"Results written to {args.output}")

    # Print summary
    allowed = sum(1 for r in results if r['verdict'] == 'ALLOWED')
    denied = sum(1 for r in results if r['verdict'] == 'DENIED')
    unknown = sum(1 for r in results if r['verdict'] == 'UNKNOWN')
    print(f"\nSummary: {allowed} allowed, {denied} denied, {unknown} unknown")

if __name__ == "__main__":
    main()
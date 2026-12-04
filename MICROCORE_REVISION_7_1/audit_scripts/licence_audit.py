#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Licence Audit Script
Conservative structured classification. Mixed licences fail. Unknown fails.
"""

import csv
import json
from pathlib import Path
import argparse

ALLOWLIST = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib",
             "CC0-1.0", "Public Domain", "CC-BY-4.0", "CC-BY-3.0", "ODC-By"}
DENYLIST = {"CC-BY-SA-3.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA",
             "GPL", "AGPL", "Research-only", "Non-commercial", "NOASSERTION", "OTHER",
             "CC-BY-SA", "CC-BY-NC", "LICENCE_UNCLEAR", "LICENCE_UNKNOWN",
             "SUBSET-LEVEL", "FLAN_DERIVATION", "GPT4_PROVENANCE", "MIXED"}

def check_licence(licence_str):
    """Conservative licence check. Exact match only. Mixed = fail. Unknown = fail."""
    licence_str = licence_str.strip()

    if not licence_str or licence_str.upper() in ("UNKNOWN", "ERROR", "N/A", ""):
        return "UNKNOWN", "Licence not specified or empty"

    # Check denylist first (conservative)
    for denied in DENYLIST:
        if denied.lower() == licence_str.lower() or denied.lower() in licence_str.lower().split():
            return "DENIED", f"Matches denylist: {denied}"

    # Check allowlist (exact match only)
    for allowed in ALLOWLIST:
        if allowed.lower() == licence_str.lower():
            return "ALLOWED", f"Exact match to allowlist: {allowed}"

    # Partial match only for compound strings like "Apache-2.0 (code) + SWH agreement"
    # In that case, the base licence must be allowed AND no denylist term present
    for allowed in ALLOWLIST:
        if allowed.lower() in licence_str.lower():
            # Check no denylist term in the string
            has_denied = any(d.lower() in licence_str.lower() for d in DENYLIST)
            if has_denied:
                return "DENIED", f"Compound licence contains denylist term: {licence_str}"
            return "CONDITIONAL", f"Partial allowlist match: {allowed} - requires verification"

    return "UNKNOWN", f"Licence not in allowlist or denylist: {licence_str}"

def main():
    parser = argparse.ArgumentParser(description="Audit dataset licences (conservative)")
    parser.add_argument("--input", help="CSV with licence_identifier column")
    parser.add_argument("--output", help="Output audit CSV")
    parser.add_argument("--dataset", help="Single licence string to check")
    args = parser.parse_args()

    if args.dataset:
        verdict, reason = check_licence(args.dataset)
        print(f"{args.dataset}: {verdict} - {reason}")
        return

    if not args.input:
        parser.error("Either --input or --dataset required")

    with open(args.input, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    results = []
    for row in rows:
        lic = row.get('licence_identifier', row.get('license', 'UNKNOWN'))
        verdict, reason = check_licence(lic)
        results.append({
            'dataset_id': row.get('dataset_id', ''),
            'licence': lic,
            'verdict': verdict,
            'reason': reason,
        })

    if args.output:
        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys(), quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            writer.writerows(results)
        print(f"Results written to {args.output}")

    allowed = sum(1 for r in results if r['verdict'] == 'ALLOWED')
    denied = sum(1 for r in results if r['verdict'] == 'DENIED')
    conditional = sum(1 for r in results if r['verdict'] == 'CONDITIONAL')
    unknown = sum(1 for r in results if r['verdict'] == 'UNKNOWN')
    print(f"Summary: {allowed} allowed, {denied} denied, {conditional} conditional, {unknown} unknown")

if __name__ == "__main__":
    main()
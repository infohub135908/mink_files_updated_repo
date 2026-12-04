#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Final Validation Script
Strict schema validation, quality threshold enforcement, unique IDs, consistency.
"""

import csv
import json
from pathlib import Path

def load_csv(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def load_jsonl(path):
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {i}: {e}")
    return entries

def check_csv_schema(path, expected_cols):
    """Check CSV has correct header and consistent row widths."""
    errors = []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            errors.append(f"{path}: empty file")
            return errors
        if header != expected_cols:
            errors.append(f"{path}: header mismatch. Expected {len(expected_cols)} cols, got {len(header)}")
        for i, row in enumerate(reader, 2):
            if len(row) != len(header):
                errors.append(f"{path}: row {i} has {len(row)} cols (expected {len(header)})")
    return errors

def main():
    all_errors = []
    all_warnings = []

    base = Path(".")
    print("Running Rev 7.1 validation...")

    # 1. Check CSV schemas
    print("  Checking CSV schemas...")
    expected_selected_cols = ["dataset_id", "canonical_name", "provider", "canonical_url", "data_url",
        "version", "revision_or_commit", "config", "split", "format", "raw_record_count",
        "sampled_record_count", "actual_dataset_bytes", "licence_identifier", "licence_scope",
        "upstream_licence_status", "file_level_licence_status", "access_status", "gated_status",
        "access_verified_utc", "evidence_reference", "sample_audit_status", "quality_score",
        "quality_decision", "priority", "provenance_status", "download_ready", "training_readiness",
        "retrieval_kb", "duplicate_status", "contamination_status", "privacy_status",
        "security_status", "audit_status", "selection_decision", "limitations", "evidence_notes",
        "audit_date", "primary_training_stage", "primary_content_category",
        "secondary_domain_tags", "language_tags", "raw_token_count", "licence_eligible_tokens",
        "quality_filtered_tokens", "language_validated_tokens", "exact_deduplicated_tokens",
        "near_deduplicated_tokens", "final_usable_tokens", "planned_allocation_tokens",
        "actual_allocation_tokens", "selection_status", "known_limitations"]

    for csv_name in ["MICROCORE_REV7_1_BASE_PRETRAIN_SELECTED.csv", "MICROCORE_REV7_1_AGENT_ADAPTATION_SELECTED.csv",
                     "MICROCORE_REV7_1_SFT_SELECTED.csv", "MICROCORE_REV7_1_PREFERENCE_SELECTED.csv"]:
        all_errors.extend(check_csv_schema(csv_name, expected_selected_cols))

    # 2. Check JSONL parses
    print("  Checking JSONL...")
    try:
        registry = load_jsonl("MICROCORE_REV7_1_DATASET_REGISTRY.jsonl")
    except Exception as e:
        all_errors.append(f"Registry JSONL parse error: {e}")
        registry = []

    # 3. Check unique dataset IDs
    print("  Checking unique dataset IDs...")
    ids = [e['dataset_id'] for e in registry]
    if len(ids) != len(set(ids)):
        dupes = [x for x in ids if ids.count(x) > 1]
        all_errors.append(f"Duplicate dataset IDs: {dupes}")

    # 4. Check quality threshold enforcement
    print("  Checking quality threshold...")
    for e in registry:
        score = e.get('quality_score', 0)
        decision = e.get('quality_decision', '')
        status = e.get('selection_status', '')
        if status == 'SELECTED' and score < 85 and decision not in ('APPROVED_WITH_EXCEPTION',):
            all_errors.append(f"Dataset {e['dataset_id']} selected with score {score} < 85 without exception")

    # 5. Check oasst1 status consistency
    print("  Checking oasst1 consistency...")
    oasst_entries = [e for e in registry if 'oasst1' in e.get('canonical_name', '')]
    for e in oasst_entries:
        if e.get('selection_status') != 'RESERVE':
            all_errors.append(f"oasst1 selection_status is {e.get('selection_status')}, expected RESERVE")
        if e.get('quality_decision') != 'RESERVE':
            all_errors.append(f"oasst1 quality_decision is {e.get('quality_decision')}, expected RESERVE")

    # 6. Check CSS in Magicoder language list
    print("  Checking CSS in Magicoder...")
    magicoder = [e for e in registry if 'Magicoder' in e.get('canonical_name', '')]
    for e in magicoder:
        if 'css' not in e.get('language_tags', []):
            all_errors.append(f"Magicoder missing CSS in language_tags")

    # 7. Check Scala absent
    print("  Checking Scala absent...")
    for e in registry:
        if 'scala' in [l.lower() for l in e.get('language_tags', [])]:
            all_errors.append(f"Scala found in {e['dataset_id']} language_tags")
    # Check language coverage CSV
    lang_csv = load_csv("MICROCORE_REV7_1_LANGUAGE_COVERAGE.csv")
    for r in lang_csv:
        if 'scala' in r['language'].lower():
            all_errors.append(f"Scala found in language coverage: {r['language']}")

    # 8. Check 22 languages
    print("  Checking 22 languages...")
    required_langs = {"bash", "c", "cpp", "csharp", "dart", "go", "java", "javascript",
                      "kotlin", "lua", "matlab", "php", "python", "r", "ruby", "rust",
                      "sql", "swift", "typescript", "yaml", "html", "css"}
    found_langs = {r['language'].lower() for r in lang_csv if r['language'] != 'TOTAL_22_LANGS'}
    if found_langs != required_langs:
        all_errors.append(f"Language mismatch: missing={required_langs - found_langs}, extra={found_langs - required_langs}")

    # 9. Check language target sum = 7.6B
    total_lang_target = sum(int(r['target_tokens']) for r in lang_csv if r['language'] != 'TOTAL_22_LANGS')
    if total_lang_target != 7_600_000_000:
        all_errors.append(f"Language targets sum to {total_lang_target:,} != 7,600,000,000")

    # 10. Check shortfall = target - allocated for each language
    for r in lang_csv:
        if r['language'] == 'TOTAL_22_LANGS':
            continue
        target = int(r['target_tokens'])
        allocated = int(r['allocated_tokens'])
        shortfall = int(r['shortfall_tokens'])
        if shortfall != target - allocated:
            all_errors.append(f"Language {r['language']} shortfall mismatch: {shortfall:,} != {target - allocated:,}")

    # 11. Check token budget CSV
    print("  Checking token budget...")
    budget = load_csv("MICROCORE_REV7_1_TOKEN_BUDGET.csv")
    for row in budget:
        planned = int(row['planned_allocation']) if row['planned_allocation'] else 0
        usable = int(row['final_usable_tokens']) if row['final_usable_tokens'] else 0
        if planned > usable and row['allocation_status'] == 'PLANNED':
            all_errors.append(f"Budget {row['budget_id']} planned {planned:,} > usable {usable:,}")

    # 12. Check Nemotron-Pivot allocation vs pool (duplicate exposure detection)
    print("  Checking duplicate allocations...")
    nemotron_rows = [r for r in budget if 'Nemotron' in r['source_name']]
    for r in nemotron_rows:
        planned = int(r['planned_allocation'])
        usable = int(r['final_usable_tokens'])
        if planned > usable:
            all_errors.append(f"Nemotron budget {r['budget_id']} planned {planned:,} > pool {usable:,}")

    # 13. Check stage manifest consistency with registry
    print("  Checking stage manifest consistency...")
    for stage, csv_name, stage_val in [('base_pretrain', 'MICROCORE_REV7_1_BASE_PRETRAIN_SELECTED.csv', 'base_pretrain'),
                                       ('agent_adaptation', 'MICROCORE_REV7_1_AGENT_ADAPTATION_SELECTED.csv', 'agent_adaptation'),
                                       ('sft', 'MICROCORE_REV7_1_SFT_SELECTED.csv', 'sft'),
                                       ('preference', 'MICROCORE_REV7_1_PREFERENCE_SELECTED.csv', 'preference')]:
        csv_entries = load_csv(csv_name)
        reg_entries = [e for e in registry if e['primary_training_stage'] == stage_val and e['selection_status'] == 'SELECTED']
        if len(csv_entries) != len(reg_entries):
            all_errors.append(f"Stage {stage}: CSV has {len(csv_entries)} entries but registry has {len(reg_entries)}")

    # Write validation report
    report_path = Path("MICROCORE_REV7_1_FINAL_VALIDATION.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# MICROCORE Revision 7.1 — Final Validation Report\n\n")
        f.write(f"**Date:** {__import__('datetime').datetime.now().isoformat()}\n\n")

        if all_errors:
            f.write(f"## ❌ VALIDATION FAILED ({len(all_errors)} errors)\n\n")
            for i, err in enumerate(all_errors, 1):
                f.write(f"{i}. {err}\n")
        else:
            f.write("## ✅ VALIDATION PASSED\n\n")
            f.write("All mandatory checks passed.\n")

        # Summary stats
        f.write("\n## Summary Statistics\n\n")
        f.write(f"- Registry entries: {len(registry)}\n")
        f.write(f"- Selected: {sum(1 for e in registry if e['selection_status'] == 'SELECTED')}\n")
        f.write(f"- Reserve: {sum(1 for e in registry if e['selection_status'] == 'RESERVE')}\n")
        f.write(f"- Base pretrain: {sum(1 for e in registry if e['primary_training_stage'] == 'base_pretrain' and e['selection_status'] == 'SELECTED')}\n")
        f.write(f"- Agent: {sum(1 for e in registry if e['primary_training_stage'] == 'agent_adaptation' and e['selection_status'] == 'SELECTED')}\n")
        f.write(f"- SFT: {sum(1 for e in registry if e['primary_training_stage'] == 'sft' and e['selection_status'] == 'SELECTED')}\n")
        f.write(f"- Preference: {sum(1 for e in registry if e['primary_training_stage'] == 'preference' and e['selection_status'] == 'SELECTED')}\n")
        f.write(f"- Rejected: {len(load_csv('MICROCORE_REV7_1_REJECTED_DATASETS.csv'))}\n")
        f.write(f"- Unverified: {len(load_csv('MICROCORE_REV7_1_UNVERIFIED_CANDIDATES.csv'))}\n")

    print(f"\nValidation report written to {report_path}")
    print(f"Errors: {len(all_errors)}")

    if all_errors:
        for err in all_errors:
            print(f"  ERROR: {err}")
        return 1
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
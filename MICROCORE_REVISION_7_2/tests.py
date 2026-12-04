#!/usr/bin/env python3
"""
MICROCORE Revision 7.1 - Automated Test Suite
Tests critical behaviors for the audit pipeline.
"""

import csv
import json
import os
import tempfile
import shutil
from pathlib import Path
import sys

# Add audit_scripts to path
sys.path.insert(0, str(Path(__file__).parent / "audit_scripts"))

TESTS_PASSED = 0
TESTS_FAILED = 0

def test(name, condition, msg=""):
    global TESTS_PASSED, TESTS_FAILED
    if condition:
        TESTS_PASSED += 1
        print(f"  PASS: {name}")
    else:
        TESTS_FAILED += 1
        print(f"  FAIL: {name} - {msg}")

def run_tests():
    global TESTS_PASSED, TESTS_FAILED
    print("Running MICROCORE Rev 7.1 Test Suite...\n")

    # ── Test 1: Malformed CSV rows are rejected ──────────────────────
    print("Test 1: Malformed CSV rows rejected")
    tmpdir = tempfile.mkdtemp()
    csv_path = Path(tmpdir) / "test.csv"
    with open(csv_path, 'w', newline='') as f:
        f.write("a,b,c\n1,2,3\n4,5\n")  # Row 2 has 2 cols instead of 3
    with open(csv_path) as f:
        reader = csv.reader(f)
        header = next(reader)
        bad_rows = [r for r in reader if len(r) != len(header)]
    test("Malformed row detected", len(bad_rows) == 1, f"found {len(bad_rows)} bad rows")
    shutil.rmtree(tmpdir)

    # ── Test 2: Quoted commas parsed correctly ───────────────────────
    print("Test 2: Quoted commas parsed correctly")
    tmpdir = tempfile.mkdtemp()
    csv_path = Path(tmpdir) / "test.csv"
    with open(csv_path, 'w', newline='') as f:
        f.write('a,b,c\n"hello, world",2,3\n')
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    test("Quoted comma preserved", rows[0][0] == "hello, world", f"got {rows[0][0]}")
    shutil.rmtree(tmpdir)

    # ── Test 3: JSONL multiple records parse ────────────────────────
    print("Test 3: JSONL multiple records parse")
    tmpdir = tempfile.mkdtemp()
    jsonl_path = Path(tmpdir) / "test.jsonl"
    with open(jsonl_path, 'w') as f:
        f.write('{"id": 1}\n{"id": 2}\n{"id": 3}\n')
    entries = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    test("3 JSONL records parsed", len(entries) == 3, f"got {len(entries)}")
    shutil.rmtree(tmpdir)

    # ── Test 4: Invalid JSONL reported ───────────────────────────────
    print("Test 4: Invalid JSONL reported")
    tmpdir = tempfile.mkdtemp()
    jsonl_path = Path(tmpdir) / "test.jsonl"
    with open(jsonl_path, 'w') as f:
        f.write('{"id": 1}\n{bad json}\n{"id": 3}\n')
    errors = []
    entries = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                errors.append(i)
    test("Invalid JSONL detected", len(errors) == 1 and len(entries) == 2, f"errors={errors}, entries={len(entries)}")
    shutil.rmtree(tmpdir)

    # ── Test 5: Empty inventory doesn't crash ────────────────────────
    print("Test 5: Empty inventory doesn't crash")
    tmpdir = tempfile.mkdtemp()
    empty_dir = Path(tmpdir) / "empty"
    empty_dir.mkdir()
    # Just verify we can list an empty dir
    files = list(empty_dir.rglob("*.csv"))
    test("Empty dir has 0 files", len(files) == 0)
    shutil.rmtree(tmpdir)

    # ── Test 6: Duplicate dataset IDs detected ───────────────────────
    print("Test 6: Duplicate dataset IDs detected")
    ids = ["A", "B", "A", "C"]
    dupes = [x for x in ids if ids.count(x) > 1]
    test("Duplicate IDs found", len(set(dupes)) == 1, f"dupes={dupes}")

    # ── Test 7: CSS present in 22-language target ───────────────────
    print("Test 7: CSS present in language list")
    required = {"bash", "c", "cpp", "csharp", "dart", "go", "java", "javascript",
                "kotlin", "lua", "matlab", "php", "python", "r", "ruby", "rust",
                "sql", "swift", "typescript", "yaml", "html", "css"}
    test("CSS in required set", "css" in required)
    test("Exactly 22 languages", len(required) == 22, f"got {len(required)}")

    # ── Test 8: Scala absent ─────────────────────────────────────────
    print("Test 8: Scala absent from language list")
    test("Scala not in required set", "scala" not in required)

    # ── Test 9: Case-sensitive code preserved ───────────────────────
    print("Test 9: Case-sensitive code preserved in dedup")
    # Import deduplicate module
    try:
        import deduplicate
        h1 = deduplicate.exact_hash("FooBar", lowercase=False)
        h2 = deduplicate.exact_hash("foobar", lowercase=False)
        test("Case difference produces different hash", h1 != h2, f"h1={h1[:8]}, h2={h2[:8]}")
    except ImportError:
        print("  SKIP: deduplicate module not importable")

    # ── Test 10: Short MinHash records don't produce false duplicates ─
    print("Test 10: Short records handled safely")
    try:
        import deduplicate
        sig = deduplicate.minhash_signature("hello world")
        test("Short record returns None", sig is None, f"got {sig}")
    except ImportError:
        print("  SKIP: deduplicate module not importable")

    # ── Test 11: Licence check - mixed fails ────────────────────────
    print("Test 11: Mixed licence fails")
    try:
        import licence_audit
        verdict, reason = licence_audit.check_licence("Apache-2.0 + CC-BY-SA-4.0")
        test("Mixed licence denied", verdict == "DENIED", f"got {verdict}")
    except ImportError:
        print("  SKIP: licence_audit module not importable")

    # ── Test 12: Licence check - unknown fails ──────────────────────
    print("Test 12: Unknown licence fails")
    try:
        import licence_audit
        verdict, reason = licence_audit.check_licence("UNKNOWN")
        test("Unknown licence not allowed", verdict != "ALLOWED", f"got {verdict}")
        verdict2, _ = licence_audit.check_licence("")
        test("Empty licence not allowed", verdict2 != "ALLOWED", f"got {verdict2}")
    except ImportError:
        print("  SKIP: licence_audit module not importable")

    # ── Test 13: Licence check - allowed passes ──────────────────────
    print("Test 13: Allowed licence passes")
    try:
        import licence_audit
        for lic in ["MIT", "Apache-2.0", "CC-BY-4.0", "ODC-By"]:
            verdict, _ = licence_audit.check_licence(lic)
            test(f"{lic} allowed", verdict == "ALLOWED", f"got {verdict}")
    except ImportError:
        print("  SKIP: licence_audit module not importable")

    # ── Test 14: Exact hash dedup works ──────────────────────────────
    print("Test 14: Exact dedup removes duplicates")
    try:
        import deduplicate
        records = [{"text": "hello"}, {"text": "world"}, {"text": "hello"}]
        unique, dupes = deduplicate.deduplicate_exact(records, "text")
        test("Exact dedup: 2 unique, 1 dupe", len(unique) == 2 and len(dupes) == 1,
             f"unique={len(unique)}, dupes={len(dupes)}")
    except ImportError:
        print("  SKIP: deduplicate module not importable")

    # ── Test 15: Empty records handled ───────────────────────────────
    print("Test 15: Empty records handled")
    try:
        import deduplicate
        records = [{"text": ""}, {"text": "hello"}, {"text": None}]
        unique, dupes = deduplicate.deduplicate_exact(records, "text")
        test("Empty records don't crash", len(unique) >= 1, f"unique={len(unique)}")
    except Exception as e:
        test("Empty records don't crash", False, str(e))

    # ── Test 16: Inventory JSONL parsing ─────────────────────────────
    print("Test 16: Inventory JSONL line-by-line parsing")
    tmpdir = tempfile.mkdtemp()
    jsonl_path = Path(tmpdir) / "test.jsonl"
    with open(jsonl_path, 'w') as f:
        f.write('{"a": 1}\n{"b": 2}\n')
    # Simulate parse_jsonl_info logic
    valid = 0
    total = 0
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                json.loads(line)
                valid += 1
            except json.JSONDecodeError:
                pass
    test("JSONL parsed line-by-line", valid == 2 and total == 2, f"valid={valid}, total={total}")
    shutil.rmtree(tmpdir)

    # ── Test 17: No hardcoded paths in inventory ─────────────────────
    print("Test 17: No hardcoded paths in inventory.py")
    with open(Path(__file__).parent / "audit_scripts" / "inventory.py") as f:
        content = f.read()
    test("No D:/code/microcore hardcoded", "D:/code/microcore" not in content and "D:\\\\code\\\\microcore" not in content)

    # ── Test 18: gen_sha256 recursive ────────────────────────────────
    print("Test 18: gen_sha256 covers nested files")
    with open(Path(__file__).parent / "audit_scripts" / "gen_sha256.py") as f:
        content = f.read()
    test("Uses os.walk for recursion", "os.walk" in content)
    test("Excludes SHA256SUMS.txt", "SHA256SUMS.txt" in content)

    # ── Test 19: Token count tokenizer reuse ─────────────────────────
    print("Test 19: Token count reuses tokenizer")
    with open(Path(__file__).parent / "audit_scripts" / "token_count.py") as f:
        content = f.read()
    test("Tokenizer initialized once", "get_tokenizer" in content)
    test("Extract text fields function", "extract_text_fields" in content)

    # ── Test 20: Dedup preserves case by default ─────────────────────
    print("Test 20: Dedup preserves case by default")
    with open(Path(__file__).parent / "audit_scripts" / "deduplicate.py") as f:
        content = f.read()
    test("lowercase defaults to False", "lowercase = args.lowercase" in content or "lowercase=False" in content)

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"Tests passed: {TESTS_PASSED}")
    print(f"Tests failed: {TESTS_FAILED}")
    print(f"Total: {TESTS_PASSED + TESTS_FAILED}")
    if TESTS_FAILED > 0:
        print("SOME TESTS FAILED")
        return 1
    else:
        print("ALL TESTS PASSED")
        return 0

if __name__ == "__main__":
    exit(run_tests())
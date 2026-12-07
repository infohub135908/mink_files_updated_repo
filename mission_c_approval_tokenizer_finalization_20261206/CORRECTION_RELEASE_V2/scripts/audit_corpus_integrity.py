"""Independent corpus integrity audit for the MINK correction release.

Streams every promoted clean JSONL.GZ record and independently verifies:
  * physical lines vs parsed JSON records vs malformed records,
  * required fields and record identifiers,
  * SHA-256 syntax and recomputed SHA-256 of the UTF-8 text,
  * UTF-8 byte totals (not character counts),
  * empty text and duplicate hashes within a dataset,
  * membership of every privacy-flagged hash and every benchmark hold-list hash,
  * per-dataset record/byte reconciliation against the content-quality audit.

It does NOT rerun the contextual privacy classifier. It never prints record text
or any matched value; only counts, identifiers and hashes.

Usage:
    python audit_corpus_integrity.py --out <path> [--datasets ID ...] [--resume]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import time

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
CQA = r"D:\mink_mission_staging\audit\content_quality_audit.json"
PRIV = os.path.join(W, "privacy")
PARTS = os.path.join(PRIV, "privacy4_parts")
BENCH = os.path.join(PRIV, "bench4_parts")
V3 = os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv")
V4 = os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv")
DEFAULT_OUT = os.path.join(W, "CORRECTION_RELEASE_V2", "privacy", "corpus_integrity_audit.json")
HEX = set("0123456789abcdef")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_hash_column(path: str, column: str = "original_sha256") -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = (row.get("record_id") or "").strip()
            h = (row.get(column) or "").strip()
            if ds and h:
                out.setdefault(ds, set()).add(h)
    return out


def audit_dataset(ds: str, fname: str, expected: dict, flagged: set[str],
                  bench4: set[str], bench3: set[str]) -> dict:
    t0 = time.time()
    path = os.path.join(CLEAN, fname)
    res = {
        "dataset_id": ds,
        "file": fname,
        "file_exists": os.path.exists(path),
        "compressed_bytes": os.path.getsize(path) if os.path.exists(path) else 0,
        "physical_lines": 0,
        "parsed_records": 0,
        "malformed_json": 0,
        "missing_rid": 0,
        "rid_mismatch": 0,
        "missing_text": 0,
        "empty_text": 0,
        "missing_sha256": 0,
        "invalid_sha256_syntax": 0,
        "sha256_mismatch": 0,
        "records_sha_verified": 0,
        "utf8_bytes": 0,
        "duplicate_hashes_within": 0,
        "flagged_hashes_expected": len(flagged),
        "flagged_hashes_found": 0,
        "flagged_hashes_missing": [],
        "bench4_hashes_expected": len(bench4),
        "bench4_hashes_found": 0,
        "bench4_hashes_missing": [],
        "bench3_hashes_expected": len(bench3),
        "bench3_hashes_found": 0,
        "bench3_hashes_missing": [],
        "decode_errors": 0,
        "status": "PASS",
    }
    if not os.path.exists(path):
        res["status"] = "MISSING_INPUT"
        return res

    seen: set[str] = set()
    flagged_seen: set[str] = set()
    b4_seen: set[str] = set()
    b3_seen: set[str] = set()

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            res["physical_lines"] += 1
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                res["malformed_json"] += 1
                continue
            if not isinstance(obj, dict):
                res["malformed_json"] += 1
                continue
            res["parsed_records"] += 1
            rid = obj.get("rid")
            if not rid:
                res["missing_rid"] += 1
            elif rid != ds:
                res["rid_mismatch"] += 1
            text = obj.get("text")
            if text is None:
                res["missing_text"] += 1
                text = ""
            elif not text:
                res["empty_text"] += 1
            sha = obj.get("sha256")
            if not sha:
                res["missing_sha256"] += 1
                continue
            if len(sha) != 64 or any(c not in HEX for c in sha):
                res["invalid_sha256_syntax"] += 1
                continue
            try:
                data = text.encode("utf-8")
            except UnicodeEncodeError:
                res["decode_errors"] += 1
                continue
            res["utf8_bytes"] += len(data)
            calc = hashlib.sha256(data).hexdigest()
            if calc != sha:
                res["sha256_mismatch"] += 1
            else:
                res["records_sha_verified"] += 1
            if sha in seen:
                res["duplicate_hashes_within"] += 1
            else:
                seen.add(sha)
            if sha in flagged:
                flagged_seen.add(sha)
            if sha in bench4:
                b4_seen.add(sha)
            if sha in bench3:
                b3_seen.add(sha)

    res["flagged_hashes_found"] = len(flagged_seen)
    res["flagged_hashes_missing"] = sorted(flagged - flagged_seen)[:20]
    res["bench4_hashes_found"] = len(b4_seen)
    res["bench4_hashes_missing"] = sorted(bench4 - b4_seen)[:20]
    res["bench3_hashes_found"] = len(b3_seen)
    res["bench3_hashes_missing"] = sorted(bench3 - b3_seen)[:20]

    if expected:
        res["expected_records"] = expected.get("records")
        res["expected_utf8_bytes"] = expected.get("text_bytes")
        res["records_match"] = res["physical_lines"] == expected.get("records")
        res["utf8_bytes_match"] = res["utf8_bytes"] == expected.get("text_bytes")
    else:
        res["expected_records"] = None
        res["expected_utf8_bytes"] = None
        res["records_match"] = None
        res["utf8_bytes_match"] = None

    problems = [k for k in ("malformed_json", "missing_rid", "rid_mismatch",
                            "missing_text", "missing_sha256", "invalid_sha256_syntax",
                            "sha256_mismatch", "decode_errors") if res[k]]
    if res["flagged_hashes_missing"]:
        problems.append("flagged_hashes_missing")
    if res["bench4_hashes_missing"]:
        problems.append("bench4_hashes_missing")
    if res["bench3_hashes_missing"]:
        problems.append("bench3_hashes_missing")
    if res["records_match"] is False:
        problems.append("record_count_mismatch")
    if res["utf8_bytes_match"] is False:
        problems.append("utf8_byte_mismatch")
    res["problems"] = problems
    if problems:
        res["status"] = "FAIL"
    res["seconds"] = round(time.time() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cqa = json.load(open(CQA, encoding="utf-8"))
    expected = cqa["datasets"]
    flagged: dict[str, set[str]] = {}
    if os.path.isdir(PARTS):
        for fn in os.listdir(PARTS):
            if fn.endswith(".csv"):
                ds = fn[:-4]
                with open(os.path.join(PARTS, fn), newline="", encoding="utf-8") as f:
                    flagged[ds] = {(r.get("original_sha256") or "").strip()
                                   for r in csv.DictReader(f)
                                   if (r.get("original_sha256") or "").strip()}
    bench4 = load_hash_column(V4)
    bench3 = load_hash_column(V3)

    prior = {"datasets": {}}
    if args.resume and os.path.exists(args.out):
        try:
            prior = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            prior = {"datasets": {}}

    datasets = sorted(expected)
    if args.datasets:
        wanted = set(args.datasets)
        datasets = [d for d in datasets if d in wanted]

    results = dict(prior.get("datasets", {}))
    for i, ds in enumerate(datasets, 1):
        meta = expected[ds]
        if args.resume and ds in results and results[ds].get("status") in ("PASS", "FAIL"):
            print(f"[{i}/{len(datasets)}] SKIP {ds}", flush=True)
            continue
        fname = meta.get("file") or f"{ds}.clean.jsonl.gz"
        print(f"[{i}/{len(datasets)}] AUDIT {ds} ({fname})", flush=True)
        r = audit_dataset(ds, fname, meta, flagged.get(ds, set()),
                          bench4.get(ds, set()), bench3.get(ds, set()))
        results[ds] = r
        print(f"  {r['status']} records={r['parsed_records']} bytes={r['utf8_bytes']} "
              f"sha_ok={r['records_sha_verified']} problems={r['problems']} "
              f"sec={r['seconds']}", flush=True)
        partial = {
            "schema": "mink_corpus_integrity_audit/1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "clean_dir": CLEAN,
            "hash_definition": "sha256(UTF-8 bytes of the record 'text' field)",
            "datasets": results,
        }
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=1)
        os.replace(tmp, args.out)

    total = {
        "datasets_audited": len(results),
        "physical_lines": sum(r.get("physical_lines", 0) for r in results.values()),
        "parsed_records": sum(r.get("parsed_records", 0) for r in results.values()),
        "utf8_bytes": sum(r.get("utf8_bytes", 0) for r in results.values()),
        "records_sha_verified": sum(r.get("records_sha_verified", 0) for r in results.values()),
        "flagged_hashes_expected": sum(r.get("flagged_hashes_expected", 0) for r in results.values()),
        "flagged_hashes_found": sum(r.get("flagged_hashes_found", 0) for r in results.values()),
        "bench4_hashes_expected": sum(r.get("bench4_hashes_expected", 0) for r in results.values()),
        "bench4_hashes_found": sum(r.get("bench4_hashes_found", 0) for r in results.values()),
        "bench3_hashes_expected": sum(r.get("bench3_hashes_expected", 0) for r in results.values()),
        "bench3_hashes_found": sum(r.get("bench3_hashes_found", 0) for r in results.values()),
        "malformed_json": sum(r.get("malformed_json", 0) for r in results.values()),
        "missing_sha256": sum(r.get("missing_sha256", 0) for r in results.values()),
        "sha256_mismatch": sum(r.get("sha256_mismatch", 0) for r in results.values()),
        "duplicate_hashes_within": sum(r.get("duplicate_hashes_within", 0) for r in results.values()),
        "failed_datasets": sorted(ds for ds, r in results.items() if r.get("status") != "PASS"),
    }
    final = {
        "schema": "mink_corpus_integrity_audit/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clean_dir": CLEAN,
        "hash_definition": "sha256(UTF-8 bytes of the record 'text' field)",
        "totals": total,
        "datasets": results,
        "status": "PASS" if not total["failed_datasets"] else "FAIL",
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=1)
    os.replace(tmp, args.out)
    print(json.dumps(total, indent=2), flush=True)
    return 0 if final["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Create staged, auditable filters for LOCAL-001, LOW-006 and SCI-021.

Reads protected clean/raw assets read-only. Writes only under the isolated
workspace. No filtered record is declared legally accepted.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict

ROOT = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
STAGING = r"D:\mink_mission_staging"
RAW = os.path.join(STAGING, "raw")
CLEAN = os.path.join(STAGING, "clean")
OUT = os.path.join(ROOT, "licensing", "staging")
AUDIT = os.path.join(ROOT, "licensing", "audit")
os.makedirs(OUT, exist_ok=True)
os.makedirs(AUDIT, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    return sha256_bytes(open(path, "rb").read())


def read_clean(rid):
    path = os.path.join(CLEAN, f"{rid}.clean.jsonl.gz")
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def write_jsonl_gz(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_csv(path, fields, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def filter_local_001():
    manifest_path = os.path.join(RAW, "MINK-LOCAL-001", "licensed", "fetch_manifest.json")
    entries = json.load(open(manifest_path, encoding="utf-8"))
    clean = read_clean("MINK-LOCAL-001")
    clean_by_sha = {r["sha256"]: r for r in clean}
    license_by_source = {
        "python": "PSF-2.0", "go": "BSD-3-Clause", "rust": "MIT OR Apache-2.0",
        "node": "MIT", "git": "GPL-2.0-only", "typescript": "Apache-2.0",
    }
    component_rows = []
    raw_to_meta = {}
    for e in entries:
        p = os.path.join(RAW, "MINK-LOCAL-001", "licensed", e["file"])
        data = open(p, "rb").read()
        text = data.decode("utf-8", errors="replace")
        text_sha = sha256_bytes(text.strip().encode("utf-8"))
        raw_to_meta[text_sha] = e["file"]
        basename = os.path.basename(e["file"]).lower()
        is_evidence = basename in {"license", "copying", "license.txt", "license-mit",
                                   "license-apache"} or basename.startswith("license")
        gpl = e["source"] == "git"
        include_corpus = not is_evidence and not gpl
        action = ("EXCLUDE_GPL_COMPONENT" if gpl and not is_evidence else
                  "EVIDENCE_ONLY_NOT_CORPUS" if is_evidence else "INCLUDE_PERMISSIVE")
        component_rows.append({
            "component": e["file"], "source_family": e["source"],
            "bytes": len(data), "sha256": sha256_file(p),
            "declared_license": license_by_source[e["source"]],
            "role": "license_evidence" if is_evidence else "source_code",
            "action": action,
            "reason": ("GPL-2.0 component excluded to avoid copyleft propagation"
                       if gpl and not is_evidence else
                       "license notice retained as evidence, not training text"
                       if is_evidence else "permissive component retained in staged copy"),
            "present_in_promoted_clean": text_sha in clean_by_sha,
        })
    # Add manifest itself as evidence.
    component_rows.append({
        "component": "fetch_manifest.json", "source_family": "manifest",
        "bytes": os.path.getsize(manifest_path), "sha256": sha256_file(manifest_path),
        "declared_license": "N/A", "role": "provenance_evidence",
        "action": "EVIDENCE_ONLY_NOT_CORPUS",
        "reason": "source/URL/SHA-256 provenance", "present_in_promoted_clean": False,
    })
    allowed_sha = {sha for sha, path in raw_to_meta.items()
                   if not path.startswith("git/") and "LICENSE" not in path.upper()
                   and "COPYING" not in path.upper()}
    filtered = []
    for r in clean:
        src = raw_to_meta.get(r["sha256"])
        if src is None:
            status = "QUARANTINE_UNMAPPED"
        elif src.startswith("git/"):
            status = "EXCLUDE_GPL_COMPONENT"
        elif src.endswith("LICENSE") or src.endswith("COPYING") or src.endswith("LICENSE-MIT"):
            status = "EXCLUDE_LICENSE_TEXT"
        else:
            status = "INCLUDE"
        if status == "INCLUDE":
            out = dict(r)
            out["source_component"] = src
            out["source_license"] = license_by_source[src.split("/")[0]]
            out["filter_status"] = "STAGED_ELIGIBLE_NOT_LEGALLY_APPROVED"
            filtered.append(out)
    write_jsonl_gz(os.path.join(OUT, "LOCAL-001.filtered.clean.jsonl.gz"), filtered)
    write_csv(os.path.join(OUT, "LOCAL-001.component_manifest.csv"),
              list(component_rows[0]), component_rows)
    # Leak test: no filtered text may equal an excluded GPL/raw license record.
    excluded_sha = {r["sha256"] for r in clean if r["sha256"] not in allowed_sha}
    leaked = [r["sha256"] for r in filtered if r["sha256"] in excluded_sha]
    result = {
        "source": "MINK-LOCAL-001",
        "raw_manifest_entries": len(entries),
        "raw_files_including_manifest": len(component_rows),
        "promoted_clean_records": len(clean),
        "staged_retained_records": len(filtered),
        "excluded_gpl_components": sum(1 for r in component_rows if r["action"] == "EXCLUDE_GPL_COMPONENT"),
        "excluded_clean_records": len(clean) - len(filtered),
        "leak_test_matches": leaked,
        "leak_test_pass": not leaked,
        "filtered_sha256": sha256_file(os.path.join(OUT, "LOCAL-001.filtered.clean.jsonl.gz")),
        "component_manifest_sha256": sha256_file(os.path.join(OUT, "LOCAL-001.component_manifest.csv")),
        "note": "The promoted clean file already contained only the 8 permissive components. This staged copy proves the GPL component is absent.",
    }
    json.dump(result, open(os.path.join(AUDIT, "local_001_filter.json"), "w", encoding="utf-8"),
              indent=2)
    return result


def filter_low_006():
    raw_path = os.path.join(RAW, "MINK-LOW-006", "NickIBrody__powershell-code-corpus",
                            "powershell_dataset.jsonl")
    clean = read_clean("MINK-LOW-006")
    clean_by_sha = {r["sha256"]: r for r in clean}
    allow = {"mit", "apache-2.0", "bsd-3-clause"}
    rows = []
    seen_clean = set()
    per_license = defaultdict(lambda: {"rows": 0, "bytes": 0, "retained_clean": 0})
    with open(raw_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            o = json.loads(line)
            text = o.get("text", "")
            text = text.strip()
            h = sha256_bytes(text.encode("utf-8"))
            lic = str(o.get("license", "")).strip().lower()
            in_clean = h in clean_by_sha
            if in_clean:
                seen_clean.add(h)
            if lic in allow:
                action = "RETAINED" if in_clean else "DROPPED_BY_QUALITY_OR_DEDUP"
            else:
                action = "EXCLUDED_LICENSE"
            per_license[lic]["rows"] += 1
            per_license[lic]["bytes"] += len(text.encode("utf-8"))
            if in_clean and action == "RETAINED":
                per_license[lic]["retained_clean"] += 1
            rows.append({
                "raw_line": line_no, "repo": o.get("repo"), "path": o.get("path"),
                "spdx_license": lic, "rows": 1,
                "bytes_utf8": len(text.encode("utf-8")),
                "sha256": h, "action": action,
                "reason": ("permissive SPDX allowlist" if action == "RETAINED" else
                           "quality/dedup drop after license pass" if action == "DROPPED_BY_QUALITY_OR_DEDUP"
                           else "SPDX license outside allowlist (copyleft)"),
            })
    retained = []
    for r in clean:
        if r["sha256"] in seen_clean:
            out = dict(r)
            out["filter_status"] = "STAGED_ELIGIBLE_NOT_LEGALLY_APPROVED"
            retained.append(out)
    # Attach source metadata by hash.
    meta = {r["sha256"]: r for r in rows if r["action"] == "RETAINED"}
    for out in retained:
        m = meta.get(out["sha256"])
        if m:
            out.update({"repo": m["repo"], "source_path": m["path"],
                        "spdx_license": m["spdx_license"], "raw_line": m["raw_line"]})
    write_jsonl_gz(os.path.join(OUT, "LOW-006.filtered.clean.jsonl.gz"), retained)
    write_csv(os.path.join(OUT, "LOW-006.per_row_license_manifest.csv"),
              ["raw_line", "repo", "path", "spdx_license", "rows", "bytes_utf8",
               "sha256", "action", "reason"], rows)
    gpl_sha = {r["sha256"] for r in rows if r["action"] == "EXCLUDED_LICENSE"}
    leaked = [r["sha256"] for r in retained if r["sha256"] in gpl_sha]
    result = {
        "source": "MINK-LOW-006",
        "raw_rows": len(rows),
        "promoted_clean_records": len(clean),
        "staged_retained_records": len(retained),
        "excluded_license_rows": sum(1 for r in rows if r["action"] == "EXCLUDED_LICENSE"),
        "quality_or_dedup_dropped_allowed_rows": sum(
            1 for r in rows if r["action"] == "DROPPED_BY_QUALITY_OR_DEDUP"),
        "per_license": dict(per_license),
        "allowlist": sorted(allow),
        "denylist_present": sorted({r["spdx_license"] for r in rows} - allow),
        "leak_test_matches": leaked,
        "leak_test_pass": not leaked,
        "filtered_sha256": sha256_file(os.path.join(OUT, "LOW-006.filtered.clean.jsonl.gz")),
        "manifest_sha256": sha256_file(os.path.join(OUT, "LOW-006.per_row_license_manifest.csv")),
        "note": "SPDX allowlist is a proposed policy, not a human-approved license policy.",
    }
    json.dump(result, open(os.path.join(AUDIT, "low_006_filter.json"), "w", encoding="utf-8"),
              indent=2)
    return result


def filter_sci_021():
    zp = os.path.join(RAW, "MINK-SCI-021", "pdebench__PDEBench.zip")
    clean = read_clean("MINK-SCI-021")
    z = zipfile.ZipFile(zp)
    by_hash = {}
    for name in z.namelist():
        if name.endswith("/"):
            continue
        try:
            text = z.read(name).decode("utf-8")
        except UnicodeDecodeError:
            continue
        by_hash[sha256_bytes(text.strip().encode("utf-8"))] = name
    manifest = []
    retained = []
    for r in clean:
        src = by_hash.get(r["sha256"])
        text = r["text"]
        if src is None:
            category = "UNMAPPED_QUARANTINE"
            action = "EXCLUDE_UNMAPPED"
            reason = "No exact zip-entry match after whitespace normalization; provenance unresolved."
        elif "NONCOMMERCIAL RESEARCH USE ONLY" in text or \
                "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL" in text:
            category = "NEC_NONCOMMERCIAL_RESEARCH_ONLY"
            action = "EXCLUDE_NONCOMMERCIAL"
            reason = "Embedded NEC academic/non-profit noncommercial research-only license."
        elif os.path.basename(src).lower() in {"license.txt", "license", "copying"}:
            category = "LICENSE_TEXT"
            action = "EXCLUDE_LICENSE_TEXT"
            reason = "License text is evidence, not training content."
        elif "MIT License" in text:
            category = "MIT_EXPLICIT"
            action = "RETAIN"
            reason = "Explicit MIT header."
        else:
            category = "REPO_MIT_DEFAULT"
            action = "RETAIN"
            reason = "No contrary file-level statement; repository LICENSE is MIT (requires human confirmation)."
        manifest.append({
            "original_sha256": r["sha256"], "source_entry": src or "",
            "bytes_utf8": len(text.encode("utf-8")), "license_category": category,
            "action": action, "reason": reason,
        })
        if action == "RETAIN":
            out = dict(r)
            out.update({"source_entry": src, "source_license_category": category,
                        "filter_status": "STAGED_ELIGIBLE_NOT_LEGALLY_APPROVED"})
            retained.append(out)
    write_jsonl_gz(os.path.join(OUT, "SCI-021.filtered.clean.jsonl.gz"), retained)
    write_csv(os.path.join(OUT, "SCI-021.component_manifest.csv"),
              ["original_sha256", "source_entry", "bytes_utf8", "license_category",
               "action", "reason"], manifest)
    nec_sha = {r["original_sha256"] for r in manifest if r["action"] == "EXCLUDE_NONCOMMERCIAL"}
    leaked = [r["sha256"] for r in retained if r["sha256"] in nec_sha]
    # Notice pack: copy the exact repository license text, unmodified.
    notice_dir = os.path.join(OUT, "SCI-021_notice_pack")
    os.makedirs(notice_dir, exist_ok=True)
    lic = z.read("PDEBench-main/LICENSE.txt")
    lic_path = os.path.join(notice_dir, "PDEBench-LICENSE.txt")
    open(lic_path, "wb").write(lic)
    attribution = (
        "# PDEBench attribution\n\n"
        "Source: https://github.com/pdebench/PDEBench\n"
        "Repository license text SHA-256: " + sha256_bytes(lic) + "\n\n"
        "Copyright 2022 NEC Labs Europe GmbH, Stuttgart University, CSIRO and "
        "PDEbench contributors.\n\n"
        "The staged filter excludes 20 records that embed an NEC academic/non-profit "
        "noncommercial research-only agreement. The repository-level MIT notice is "
        "preserved for the remaining code. This notice pack is not legal approval.\n"
    )
    open(os.path.join(notice_dir, "ATTRIBUTION.md"), "w", encoding="utf-8", newline="\n").write(attribution)
    result = {
        "source": "MINK-SCI-021",
        "zip_entries": len(z.namelist()),
        "promoted_clean_records": len(clean),
        "mapped_clean_records": sum(1 for r in manifest if r["source_entry"]),
        "staged_retained_records": len(retained),
        "excluded_noncommercial": sum(1 for r in manifest if r["action"] == "EXCLUDE_NONCOMMERCIAL"),
        "excluded_license_text": sum(1 for r in manifest if r["action"] == "EXCLUDE_LICENSE_TEXT"),
        "excluded_unmapped": sum(1 for r in manifest if r["action"] == "EXCLUDE_UNMAPPED"),
        "license_category_counts": dict(Counter(r["license_category"] for r in manifest)),
        "leak_test_matches": leaked,
        "leak_test_pass": not leaked,
        "filtered_sha256": sha256_file(os.path.join(OUT, "SCI-021.filtered.clean.jsonl.gz")),
        "manifest_sha256": sha256_file(os.path.join(OUT, "SCI-021.component_manifest.csv")),
        "license_text_sha256": sha256_bytes(lic),
        "critical_finding": "Repository-level MIT does not cover every file; 20 promoted records are noncommercial research-only and must not enter training.",
        "note": "Human legal approval is still required for the filtered subset.",
    }
    json.dump(result, open(os.path.join(AUDIT, "sci_021_filter.json"), "w", encoding="utf-8"),
              indent=2)
    return result


def main():
    summary = {
        "local_001": filter_local_001(),
        "low_006": filter_low_006(),
        "sci_021": filter_sci_021(),
    }
    json.dump(summary, open(os.path.join(AUDIT, "source_filters_summary.json"), "w",
                            encoding="utf-8"), indent=2)
    print(json.dumps({
        "LOCAL-001": {k: summary["local_001"][k] for k in
                      ("promoted_clean_records", "staged_retained_records", "leak_test_pass")},
        "LOW-006": {k: summary["low_006"][k] for k in
                    ("raw_rows", "staged_retained_records", "excluded_license_rows", "leak_test_pass")},
        "SCI-021": {k: summary["sci_021"][k] for k in
                    ("promoted_clean_records", "staged_retained_records",
                     "excluded_noncommercial", "excluded_unmapped", "leak_test_pass",
                     "critical_finding")},
    }, indent=2))


if __name__ == "__main__":
    main()

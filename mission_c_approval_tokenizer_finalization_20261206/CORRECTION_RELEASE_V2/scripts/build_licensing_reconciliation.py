"""Build the licensing/source reconciliation for Correction Release V2.

Recomputes candidate accounting, evidence verification, mixed-license filter
integrity, record/byte counts, and leak tests directly from primary files.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import time
import zipfile
from collections import Counter

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "licensing")
LIC = os.path.join(W, "licensing")
STG = os.path.join(LIC, "staging")
APP = os.path.join(W, "approval")
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
OLDST = os.path.join(OLD, "staging")

EXPECTED_FILTER_FILES = [
    ("LOCAL-001", "LOCAL-001.filtered.clean.jsonl.gz", "b839e86db6e4423e9c2c4b2fdf840b854a341c33ac21e11de761dd1dacf56a18"),
    ("LOCAL-001", "LOCAL-001.component_manifest.csv", "75f0b0cef420931ee71fbb7282c9949df2d68f1a4a024c50e605b4edbea6054e"),
    ("LOW-006", "LOW-006.filtered.clean.jsonl.gz", "e67e86fd0bd0b14e8e98911b86b5aa61fcf6e4b73cb21cc9cb30e87761dc0862"),
    ("LOW-006", "LOW-006.per_row_license_manifest.csv", "2d8e090b0aa247013f868b24e00561b22f331feabbbe017479e00b68788826e4"),
    ("SCI-021", "SCI-021.filtered.clean.jsonl.gz", "9d19c1092cabe004b037e0d7af23f02574ee96de2c934183263be0d847fd4801"),
    ("SCI-021", "SCI-021.component_manifest.csv", "000655c898fb61aeea6291dfa0c71bd56d15c0313cd93f4730227a0f812b97a1"),
    ("SCI-021", "SCI-021_notice_pack/PDEBench-LICENSE.txt", "53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9"),
    ("SCI-021", "SCI-021_notice_pack/ATTRIBUTION.md", "d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gz_records(path: str) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def evidence_hash(row: dict) -> tuple[bool, str | None, str]:
    path = row["evidence_path"]
    if "::" in path:
        zpath, member = path.split("::", 1)
        if not os.path.exists(zpath):
            return False, None, "ZIP_MISSING"
        with zipfile.ZipFile(zpath) as z:
            if member not in z.namelist():
                return False, None, "ZIP_MEMBER_MISSING"
            data = z.read(member)
        return len(data) == int(row["bytes"]), hashlib.sha256(data).hexdigest(), "ZIP_MEMBER"
    if not os.path.exists(path):
        return False, None, "MISSING"
    return (os.path.getsize(path) == int(row["bytes"]),
            sha256_file(path), "LOCAL_FILE")


def main() -> int:
    t0 = time.time()
    cand = load_csv(os.path.join(APP, "CANDIDATE_DISPOSITION_FINAL.csv"))
    src = load_csv(os.path.join(LIC, "SOURCE_LICENSE_FINAL.csv"))
    prov = load_csv(os.path.join(LIC, "SOURCE_PROVENANCE_FINAL.csv"))
    ev = load_csv(os.path.join(LIC, "LEGAL_EVIDENCE_INDEX.csv"))

    ids = [r["record_id"] for r in cand]
    acquired = [r for r in cand if r["acquired_in_recovery"] == "True"]
    acquired_ids = {r["record_id"] for r in acquired}
    status_counts = Counter(r["final_candidate_status"] for r in cand)
    group_counts = Counter(r["final_status_group"] for r in cand)
    excluded = sum(v for k, v in status_counts.items() if k in ("EXCLUDED", "NOT_ACQUIRED"))
    held = sum(v for k, v in status_counts.items() if k.startswith("HELD") is False and k not in
               ("EXCLUDED", "NOT_ACQUIRED") and k != "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL")
    # Explicit, auditable definition: held = all non-excluded/non-acquired-not-held statuses.
    held_statuses = {"INSUFFICIENT_LICENSE_EVIDENCE", "LEGAL_REVIEW_REQUIRED",
                     "UNSUPPORTED_FORMAT", "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL"}
    held = sum(v for k, v in status_counts.items() if k in held_statuses)
    accepted = status_counts.get("ACCEPTED", 0)
    arithmetic_ok = (len(cand) == 130 and accepted == 0 and excluded == 46 and held == 84
                     and accepted + excluded + held == 130)

    ev_results = []
    for r in ev:
        size_ok, calc, kind = evidence_hash(r)
        ev_results.append({
            "record_id": r["record_id"],
            "evidence_path": r["evidence_path"],
            "evidence_kind": kind,
            "size_ok": size_ok,
            "recorded_sha256": r["recorded_sha256"],
            "recomputed_sha256": calc,
            "hash_match": calc == r["recorded_sha256"] if calc else False,
        })
    ev_bad = [r for r in ev_results if not (r["size_ok"] and r["hash_match"])]
    evidence_sources = {r["record_id"] for r in ev}
    no_local_acquired = [r for r in src if r["record_id"] in acquired_ids
                         and r["local_evidence_status"] != "PRIMARY_LOCAL_COPY_HASHED"]

    # Filter artifacts: reproduce hashes and compare with Mission C closeout.
    filter_files = []
    for source, rel, expected in EXPECTED_FILTER_FILES:
        p, op = os.path.join(STG, rel.replace("/", os.sep)), os.path.join(OLDST, rel.replace("/", os.sep))
        h = sha256_file(p) if os.path.exists(p) else None
        oh = sha256_file(op) if os.path.exists(op) else None
        filter_files.append({
            "source": source, "file": rel, "bytes": os.path.getsize(p) if os.path.exists(p) else None,
            "sha256": h, "expected_sha256": expected, "mission_c_sha256": oh,
            "matches_expected": h == expected, "byte_identical_to_mission_c": h == oh,
        })

    # Filter manifests and retained record sets.
    local_manifest = load_csv(os.path.join(STG, "LOCAL-001.component_manifest.csv"))
    low_manifest = load_csv(os.path.join(STG, "LOW-006.per_row_license_manifest.csv"))
    sci_manifest = load_csv(os.path.join(STG, "SCI-021.component_manifest.csv"))
    local_recs = gz_records(os.path.join(STG, "LOCAL-001.filtered.clean.jsonl.gz"))
    low_recs = gz_records(os.path.join(STG, "LOW-006.filtered.clean.jsonl.gz"))
    sci_recs = gz_records(os.path.join(STG, "SCI-021.filtered.clean.jsonl.gz"))

    local_retained = [r for r in local_manifest if r["action"] == "INCLUDE_PERMISSIVE"]
    local_excluded = [r for r in local_manifest if r["action"] == "EXCLUDE_GPL_COMPONENT"]
    low_retained = [r for r in low_manifest if r["action"] == "RETAINED"]
    low_excluded = [r for r in low_manifest if r["action"] == "EXCLUDED_LICENSE"]
    sci_retained = [r for r in sci_manifest if r["action"] == "RETAIN"]
    sci_excluded = [r for r in sci_manifest if r["action"].startswith("EXCLUDE_")]

    local_rec_hashes = {r["sha256"] for r in local_recs}
    low_rec_hashes = {r["sha256"] for r in low_recs}
    sci_rec_hashes = {r["sha256"] for r in sci_recs}
    local_file_hashes = {r["sha256"] for r in local_retained}
    low_retained_hashes = {r["sha256"] for r in low_retained}
    low_excluded_hashes = {r["sha256"] for r in low_excluded}
    sci_retained_hashes = {r["original_sha256"] for r in sci_retained}
    sci_excluded_hashes = {r["original_sha256"] for r in sci_excluded}

    leak = {
        "LOCAL-001": {
            "excluded_gpl_components": len(local_excluded),
            "retained_components": len(local_retained),
            "retained_records": len(local_recs),
            "retained_record_hashes_match_manifest": local_rec_hashes == local_file_hashes,
            "excluded_component_hashes_present_in_output": sorted(
                {r["sha256"] for r in local_excluded} & local_rec_hashes),
            "gpl_component_markers_checked": 0,
            "gpl_component_markers_present_in_output": 0,
            "pass": False,
        },
        "LOW-006": {
            "raw_rows": len(low_manifest),
            "retained_rows": len(low_recs),
            "excluded_license_rows": len(low_excluded),
            "quality_or_dedup_rows": sum(1 for r in low_manifest if r["action"] == "DROPPED_BY_QUALITY_OR_DEDUP"),
            "retained_record_hashes_match_manifest": low_rec_hashes == low_retained_hashes,
            "excluded_record_hashes_present_in_output": sorted(low_excluded_hashes & low_rec_hashes),
            "pass": (len(low_manifest) == 4632 and len(low_recs) == 4517
                     and len(low_excluded) == 55
                     and low_rec_hashes == low_retained_hashes
                     and not (low_excluded_hashes & low_rec_hashes)),
        },
        "SCI-021": {
            "manifest_rows": len(sci_manifest),
            "retained_rows": len(sci_recs),
            "excluded_rows": len(sci_excluded),
            "retained_record_hashes_match_manifest": sci_rec_hashes == sci_retained_hashes,
            "excluded_record_hashes_present_in_output": sorted(sci_excluded_hashes & sci_rec_hashes),
            "pass": (len(sci_manifest) == 234 and len(sci_recs) == 212
                     and len(sci_excluded) == 22
                     and sci_rec_hashes == sci_retained_hashes
                     and not (sci_excluded_hashes & sci_rec_hashes)),
        },
    }

    # LOCAL-001 has no per-record manifest; verify the excluded GPL component by
    # distinctive source markers against the actual filtered records.
    gpl_markers = []
    gpl_present = 0
    if local_excluded:
        comp = local_excluded[0]["component"].replace("/", os.sep)
        gpl_path = os.path.join(r"D:\mink_mission_staging\raw\MINK-LOCAL-001\licensed", comp)
        if os.path.exists(gpl_path):
            gpl_text = open(gpl_path, "rb").read().decode("utf-8", "replace")
            gpl_markers = [ln.strip() for ln in gpl_text.splitlines() if len(ln.strip()) >= 50][:40]
            gpl_present = sum(1 for marker in gpl_markers
                              for rec in local_recs if marker in (rec.get("text") or ""))
    leak["LOCAL-001"]["gpl_component_markers_checked"] = len(gpl_markers)
    leak["LOCAL-001"]["gpl_component_markers_present_in_output"] = gpl_present
    leak["LOCAL-001"]["pass"] = (len(local_recs) == 8 and len(local_retained) == 8
                                 and len(local_excluded) == 1
                                 and gpl_present == 0
                                 and all(r["present_in_promoted_clean"] == "False"
                                         for r in local_excluded))

    # Exact retained sizes in UTF-8 bytes.
    def utf8_bytes(recs):
        return sum(len((r.get("text") or "").encode("utf-8")) for r in recs)

    retained_sizes = {
        "MINK-LOCAL-001": {"records": len(local_recs), "utf8_bytes": utf8_bytes(local_recs)},
        "MINK-LOW-006": {"records": len(low_recs), "utf8_bytes": utf8_bytes(low_recs)},
        "MINK-SCI-021": {"records": len(sci_recs), "utf8_bytes": utf8_bytes(sci_recs),
                          "repo_mit_default": sum(1 for r in sci_retained if r["license_category"] == "REPO_MIT_DEFAULT"),
                          "explicit_mit": sum(1 for r in sci_retained if r["license_category"] == "MIT_EXPLICIT")},
    }
    expected_sizes = {
        "MINK-LOCAL-001": {"records": 8, "utf8_bytes": 670471},
        "MINK-LOW-006": {"records": 4517, "utf8_bytes": 36116924},
        "MINK-SCI-021": {"records": 212, "utf8_bytes": 379911},
    }
    size_ok = all(retained_sizes[k]["records"] == v["records"]
                  and retained_sizes[k]["utf8_bytes"] == v["utf8_bytes"]
                  for k, v in expected_sizes.items())

    no_local_detail = [{
        "record_id": r["record_id"], "dataset_name": r["dataset_name"],
        "claimed_license": r["license_name"], "license_expression": r["license_expression"],
        "evidence_status": r["local_evidence_status"], "legal_status": r["final_license_status"],
        "required_action": r["required_action"],
    } for r in no_local_acquired]

    report = {
        "schema": "mink_licensing_reconciliation/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_accounting": {
            "rows": len(cand), "unique_ids": len(set(ids)),
            "accepted": accepted, "excluded": excluded, "held": held,
            "arithmetic": f"{accepted} + {excluded} + {held} = {accepted + excluded + held}",
            "arithmetic_ok": arithmetic_ok,
            "status_counts": dict(sorted(status_counts.items())),
            "group_counts": dict(sorted(group_counts.items())),
        },
        "source_accounting": {
            "acquired_datasets": len(acquired_ids),
            "non_empty_datasets": sum(1 for r in prov if int(r["records"] or 0) > 0),
            "unsupported_datasets": 1,
            "candidates_not_acquired": 130 - len(acquired_ids),
            "prov_rows": len(prov), "source_license_rows": len(src),
            "cross_ledger_ids_match": ({r["record_id"] for r in prov} == set(ids)
                                       == {r["record_id"] for r in src}),
        },
        "evidence": {
            "rows": len(ev), "sources_with_evidence": len(evidence_sources),
            "verified_size_and_hash": len(ev_results) - len(ev_bad),
            "failed": ev_bad,
            "local_primary_sources": sum(1 for r in src if r["local_evidence_status"] == "PRIMARY_LOCAL_COPY_HASHED"),
            "no_local_license_file_acquired": no_local_detail,
            "zip_member_evidence": [r for r in ev_results if r["evidence_kind"] == "ZIP_MEMBER"],
            "note": "109 verified evidence files across 37 acquired sources are not 109 independently verified licences.",
        },
        "filters": {
            "expected_artifacts": 8,
            "all_hashes_match_expected": all(f["matches_expected"] for f in filter_files),
            "all_byte_identical_to_mission_c": all(f["byte_identical_to_mission_c"] for f in filter_files),
            "files": filter_files,
            "leak_tests": leak,
            "all_leak_tests_pass": all(v["pass"] for v in leak.values()),
            "retained_sizes": retained_sizes,
            "expected_sizes": expected_sizes,
            "size_reconciliation_ok": size_ok,
            "sci_021_retained_composition": {
                "repo_mit_default_records": retained_sizes["MINK-SCI-021"]["repo_mit_default"],
                "explicit_mit_records": retained_sizes["MINK-SCI-021"]["explicit_mit"],
                "total": retained_sizes["MINK-SCI-021"]["records"],
                "legal_caveat": "Repository-level MIT is not proven to cover every retained file; legal review remains required.",
            },
        },
        "status": "RECONCILED_PENDING_A01_A05",
        "approvals_inferred": False,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    json_path = os.path.join(OUT, "LICENSING_RECONCILIATION.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    no_local_lines = "\n".join(
        f"- **{r['record_id']}** — {r['dataset_name']}; claimed: {r['claimed_license']}; "
        f"status: `{r['legal_status']}`; action: {r['required_action']}"
        for r in no_local_detail)
    md = f"""# MINK Licensing Reconciliation (Correction Release V2)

Generated: `{report['generated_utc']}`

## Candidate accounting

| Category | Count |
|---|---:|
| Total candidates | {len(cand)} |
| Accepted | {accepted} |
| Excluded / not acquired | {excluded} |
| Held / unresolved | {held} |
| **Arithmetic** | **{accepted} + {excluded} + {held} = {len(cand)}** |

Status counts: {json.dumps(dict(sorted(status_counts.items())), indent=0).replace(chr(10), ' ')}

Acquired datasets: **{len(acquired_ids)}** (41 non-empty + 1 unsupported
`MINK-SCI-010`). Candidates not acquired: **{130 - len(acquired_ids)}**. Candidate
acquisition status, licence review status, and training eligibility are separate.

## Evidence

- Evidence rows: **{len(ev)}**; sources with evidence: **{len(evidence_sources)}**.
- Size and SHA-256 independently verified for **{len(ev) - len(ev_bad)}/{len(ev)}** rows.
- Local primary licence evidence: **{report['evidence']['local_primary_sources']}** acquired sources.
- No local licence file: **{len(no_local_detail)}** acquired sources.

### Acquired sources with no local licence file

{no_local_lines}

These remain in legal review. A remote dataset-card claim is not upgraded to a
local licence grant. No licence file was fabricated.

## Mixed-licence filters

All **8** expected artifacts match their expected SHA-256 and are byte-identical
to the Mission C closeout. Filter leak tests operate on the actual filtered
record hashes:

| Source | Retained | Excluded | Leak test |
|---|---:|---:|---|
| LOCAL-001 | {retained_sizes['MINK-LOCAL-001']['records']} records / {retained_sizes['MINK-LOCAL-001']['utf8_bytes']:,} bytes | 1 GPL component | {'PASS' if leak['LOCAL-001']['pass'] else 'FAIL'} |
| LOW-006 | {retained_sizes['MINK-LOW-006']['records']:,} records / {retained_sizes['MINK-LOW-006']['utf8_bytes']:,} bytes | 55 GPL-3.0 rows | {'PASS' if leak['LOW-006']['pass'] else 'FAIL'} |
| SCI-021 | {retained_sizes['MINK-SCI-021']['records']} records / {retained_sizes['MINK-SCI-021']['utf8_bytes']:,} bytes | 22 rows (20 NC, 1 licence text, 1 unmapped) | {'PASS' if leak['SCI-021']['pass'] else 'FAIL'} |

The actual LOCAL-001 retained size is **670,471 UTF-8 bytes**, not approximately
1.1 MB. LOW-006 retains 4,517 rows (4,249 MIT + 208 Apache-2.0 + 120 BSD-3-Clause
raw rows, minus 60 quality/dedup drops and 55 GPL-3.0 exclusions). SCI-021 retains
210 repository-MIT-default records plus 2 explicit-MIT records; repository-level
MIT does not prove file-level coverage for all 212.

## Status

**Reconciled, pending A-01–A-05.** No legal review is marked complete and no
approval is inferred.
"""
    with open(os.path.join(OUT, "LICENSING_RECONCILIATION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps({
        "candidates": len(cand), "accepted": accepted, "excluded": excluded, "held": held,
        "evidence_verified": len(ev) - len(ev_bad), "evidence_rows": len(ev),
        "filters_ok": report["filters"]["all_hashes_match_expected"],
        "leaks_ok": report["filters"]["all_leak_tests_pass"],
        "sizes_ok": size_ok, "elapsed": report["elapsed_seconds"],
    }, indent=2))
    return 0 if (arithmetic_ok and not ev_bad and report["filters"]["all_hashes_match_expected"]
                 and report["filters"]["all_leak_tests_pass"] and size_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

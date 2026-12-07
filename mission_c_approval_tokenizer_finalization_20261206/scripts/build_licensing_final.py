"""Build final licensing deliverables from verified Mission C evidence.

No approval is inferred: every acquired source stays HELD except SCI-010
(unsupported) and the three filtered sources (accept-after-filtering-pending).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
FILTERED = {"MINK-LOCAL-001", "MINK-LOW-006", "MINK-SCI-021"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def final_status(row):
    cid = row["record_id"]
    acq = row["acquired_in_recovery"] == "True"
    cs = row["candidate_status"]
    if cs == "UNSUPPORTED_FORMAT":
        return "UNSUPPORTED_FORMAT", "HELD_UNSUPPORTED", "Raw genomic FASTA/taxonomy; contributes 0 records."
    if acq and cid in FILTERED:
        return ("ACCEPT_AFTER_FILTERING_PENDING_APPROVAL", "HELD_PENDING_APPROVAL",
                "Mixed-licence filter applied with zero leakage; human sign-off open.")
    if acq:
        return ("LEGAL_REVIEW_REQUIRED", "HELD_PENDING_APPROVAL",
                "Acquired; license evidence preliminary acceptable but authorised human sign-off open.")
    if cs in ("EXCLUDE", "DUPLICATE_SOURCE"):
        return "EXCLUDED", "EXCLUDED", "Excluded by prior evidence (not a training candidate)."
    if cs == "INACCESSIBLE_OR_UNAVAILABLE":
        return "NOT_ACQUIRED", "NOT_ACQUIRED", "Never acquired; inaccessible/unavailable."
    if cs == "INSUFFICIENT_EVIDENCE":
        return ("INSUFFICIENT_LICENSE_EVIDENCE", "HELD_PENDING_APPROVAL",
                "Never acquired; remote-claim-only or insufficient licence evidence.")
    return "NOT_ACQUIRED", "NOT_ACQUIRED", "Not acquired."


def main():
    rec = list(csv.DictReader(open(os.path.join(OLD, "CANDIDATE_DISPOSITION_RECONCILIATION.csv"), encoding="utf-8")))
    lic = list(csv.DictReader(open(os.path.join(OLD, "LICENSING_EVIDENCE_MATRIX.csv"), encoding="utf-8")))
    lic_by = {r["record_id"]: r for r in lic}
    cqa = json.load(open(os.path.join(STAGING, "audit", "content_quality_audit.json"), encoding="utf-8"))
    ds = cqa["datasets"]
    lj = json.load(open(os.path.join(OLD, "audit", "licensing_evidence_matrix.json"), encoding="utf-8"))
    evid = lj["local_evidence_hashes"]

    disp_rows, prov_rows, lic_rows, evid_rows = [], [], [], []
    counts = {}
    for r in rec:
        cid = r["record_id"]
        st, grp, why = final_status(r)
        counts[grp] = counts.get(grp, 0) + 1
        l = lic_by.get(cid, {})
        disp_rows.append({
            "record_id": cid, "dataset_name": r["canonical_dataset_name"],
            "source_family_id": r["source_family_id"], "family_role": r["family_role"],
            "access_verdict": r["access_verdict"],
            "acquired_in_recovery": r["acquired_in_recovery"],
            "license_expression": r["license_expression"],
            "legal_verdict": r["legal_verdict"],
            "preliminary_decision": l.get("preliminary_decision", ""),
            "human_approval_required": l.get("human_approval_required", ""),
            "final_candidate_status": st,
            "final_status_group": grp,
            "included_in_training": "False",
            "blocking_reason": why,
            "evidence_refs": r["evidence_refs"],
        })
        d = ds.get(cid)
        prov_rows.append({
            "record_id": cid, "dataset_name": r["canonical_dataset_name"],
            "source_family_id": r["source_family_id"],
            "acquisition_status": "ACQUIRED" if r["acquired_in_recovery"] == "True" else "NOT_ACQUIRED",
            "promoted_clean_file": d["file"] if d else "",
            "records": d["records"] if d else 0,
            "utf8_bytes": d["text_bytes"] if d else 0,
            "compressed_bytes": d["size_bytes"] if d else 0,
            "source_evidence": l.get("license_evidence_url", ""),
            "provenance_verified": "True" if (d and d.get("gzip_ok") and d.get("sha_mismatch") == 0) else "False",
        })
        lic_rows.append({
            "record_id": cid, "dataset_name": r["canonical_dataset_name"],
            "license_name": l.get("license_name", ""),
            "license_expression": r["license_expression"],
            "license_confidence": l.get("license_confidence", ""),
            "local_evidence_status": l.get("local_evidence_status", ""),
            "local_evidence_files": l.get("local_evidence_files", ""),
            "legal_verdict": r["legal_verdict"],
            "preliminary_decision": l.get("preliminary_decision", ""),
            "human_approval_required": l.get("human_approval_required", ""),
            "final_license_status": st,
            "required_action": l.get("required_action", ""),
        })
        for e in evid.get(cid, []):
            raw = e["path"]
            if "::" in raw:
                zpath, member = raw.split("::", 1)
                p = os.path.join(STAGING, zpath.replace("\\", os.sep))
                present = os.path.exists(p)
                ok = False
                if present:
                    try:
                        import zipfile
                        with zipfile.ZipFile(p) as z:
                            ok = hashlib.sha256(z.read(member)).hexdigest() == e["sha256"]
                    except Exception:
                        ok = False
                evid_rows.append({"record_id": cid, "evidence_path": p + "::" + member,
                                  "bytes": e["bytes"], "recorded_sha256": e["sha256"],
                                  "verified_present": present, "verified_hash": ok})
                continue
            p = os.path.join(STAGING, raw.replace("\\", os.sep))
            present = os.path.exists(p)
            ok = present and sha256_file(p) == e["sha256"]
            evid_rows.append({"record_id": cid, "evidence_path": p, "bytes": e["bytes"],
                              "recorded_sha256": e["sha256"], "verified_present": present,
                              "verified_hash": ok})

    def write(path, fields, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    os.makedirs(os.path.join(W, "approval"), exist_ok=True)
    os.makedirs(os.path.join(W, "licensing"), exist_ok=True)
    write(os.path.join(W, "approval", "CANDIDATE_DISPOSITION_FINAL.csv"), list(disp_rows[0]), disp_rows)
    write(os.path.join(W, "licensing", "SOURCE_PROVENANCE_FINAL.csv"), list(prov_rows[0]), prov_rows)
    write(os.path.join(W, "licensing", "SOURCE_LICENSE_FINAL.csv"), list(lic_rows[0]), lic_rows)
    write(os.path.join(W, "licensing", "LEGAL_EVIDENCE_INDEX.csv"), list(evid_rows[0]), evid_rows)

    # Attribution and notices pack
    att = os.path.join(W, "ATTRIBUTION_AND_NOTICES")
    os.makedirs(att, exist_ok=True)
    src_notice = os.path.join(W, "licensing", "staging", "SCI-021_notice_pack")
    for f in ("PDEBench-LICENSE.txt", "ATTRIBUTION.md"):
        if os.path.exists(os.path.join(src_notice, f)):
            shutil.copy2(os.path.join(src_notice, f), os.path.join(att, f))
    for f in ("LOCAL-001.component_manifest.csv", "LOW-006.per_row_license_manifest.csv",
              "SCI-021.component_manifest.csv"):
        p = os.path.join(W, "licensing", "staging", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(att, f))

    summary = {
        "schema": "mink_licensing_final/1",
        "candidates": len(rec),
        "final_status_counts": counts,
        "accepted": counts.get("ACCEPTED", 0),
        "excluded_from_corpus": counts.get("EXCLUDED", 0) + counts.get("NOT_ACQUIRED", 0),
        "held": counts.get("HELD_PENDING_APPROVAL", 0) + counts.get("HELD_UNSUPPORTED", 0),
        "acquired": sum(1 for r in rec if r["acquired_in_recovery"] == "True"),
        "evidence_files": len(evid_rows),
        "evidence_verified": sum(1 for e in evid_rows if e["verified_hash"]),
        "evidence_missing_or_mismatched": [e for e in evid_rows if not e["verified_hash"]],
        "filtered_sources": sorted(FILTERED),
        "no_approval_inferred": True,
    }
    with open(os.path.join(W, "licensing", "LICENSING_FINAL_SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Build the 130-source licensing evidence matrix.

License verdicts remain the Phase C preliminary verdicts. This script does not
invent legal approval. For acquired sources it hashes the locally preserved
license/README evidence; for sources never acquired it marks remote claims as
not independently re-verified in this mission.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import zipfile
from collections import Counter

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
MASTER = r"D:\code\mink\MINK_MASTER_DATASET_SELECTION.csv"
OUT_CSV = os.path.join(ROOT, "deliverables", "LICENSING_EVIDENCE_MATRIX.csv")
OUT_JSON = os.path.join(ROOT, "audit", "licensing_evidence_matrix.json")

ACQUIRED = None
LICENSE_NAMES = {"readme.md", "license", "license.txt", "license.md", "copying",
                 "copying.txt", "notice", "notice.txt", "license-mit", "license-apache",
                 "fetch_manifest.json"}

FIELDS = [
    "record_id", "dataset_name", "source_family_id", "family_role",
    "prior_selection_status", "access_verdict", "acquired_in_recovery",
    "license_name", "license_expression", "license_scope", "license_confidence",
    "license_evidence_url", "local_evidence_status", "local_evidence_files",
    "legal_verdict", "commercial_use_status", "attribution_obligations",
    "sharealike_obligations", "copyleft_implications",
    "noncommercial_restrictions", "unresolved_legal_issues",
    "preliminary_decision", "human_approval_required", "approval_status",
    "required_action", "notes",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def local_evidence(record_id):
    out = []
    raw = os.path.join(STAGING, "raw", record_id)
    if not os.path.isdir(raw):
        return out
    for dirpath, dirnames, filenames in os.walk(raw):
        dirnames[:] = [d for d in dirnames if d not in
                       {".cache", ".git", "__pycache__", "node_modules"}]
        depth = os.path.relpath(dirpath, raw).count(os.sep)
        if depth > 4:
            dirnames[:] = []
            continue
        for name in filenames:
            if name.lower() in LICENSE_NAMES:
                p = os.path.join(dirpath, name)
                if os.path.getsize(p) <= 2_000_000:
                    out.append({
                        "path": os.path.relpath(p, STAGING),
                        "bytes": os.path.getsize(p),
                        "sha256": sha256_file(p),
                    })
    if record_id == "MINK-SCI-021":
        zpath = os.path.join(raw, "pdebench__PDEBench.zip")
        if os.path.isfile(zpath):
            with zipfile.ZipFile(zpath) as z:
                for n in z.namelist():
                    if n.rstrip("/").split("/")[-1].lower() in {"license.txt", "license", "copying"}:
                        data = z.read(n)
                        out.append({
                            "path": f"{os.path.relpath(zpath, STAGING)}::{n}",
                            "bytes": len(data),
                            "sha256": sha256_bytes(data),
                        })
    return out


def main():
    master = {r["record_id"]: r for r in csv.DictReader(open(MASTER, encoding="utf-8"))}
    registry = json.load(open(os.path.join(STAGING, "audit", "MINK_LICENSE_REGISTRY.json"),
                              encoding="utf-8"))
    phase_bc = {r["record_id"]: r for r in json.load(open(
        os.path.join(STAGING, "audit", "phase_bc_verification.json"), encoding="utf-8"))["records"]}
    phase_a = {r["record_id"]: r for r in json.load(open(
        os.path.join(STAGING, "audit", "phase_a_reconciliation.json"), encoding="utf-8"))["records"]}
    phase_f = {r["record_id"]: r for r in json.load(open(
        os.path.join(STAGING, "audit", "phase_f_dataset_dispositions.json"), encoding="utf-8"))["entries"]}
    reg_by_id = {r["record_id"]: r for r in registry["entries"]}

    rows = []
    hashes = {}
    for rid in sorted(master):
        mr = master[rid]
        reg = reg_by_id[rid]
        acquired = rid in phase_f
        ev = local_evidence(rid) if acquired else []
        hashes[rid] = ev
        if acquired:
            ev_status = "PRIMARY_LOCAL_COPY_HASHED" if ev else "NO_LOCAL_LICENSE_FILE_FOUND"
        else:
            ev_status = "REMOTE_CLAIM_ONLY_NOT_REVERIFIED"
        legal = phase_bc[rid]["legal_verdict"]
        if rid == "MINK-SCI-021":
            # Discovered during closeout: repository-level MIT does not cover 20
            # files that embed an NEC academic/non-profit noncommercial-only
            # agreement. Treat the source as mixed-license with mandatory filtering.
            legal = "MIXED_LICENSE_REQUIRES_FILTERING"
        if rid == "MINK-SCI-010":
            prelim = "LICENSE_EVIDENCE_ACCEPTABLE_BUT_FORMAT_UNSUPPORTED"
            action = "Exclude for unsupported format; no license conflict identified."
        elif legal == "LICENSE_VERIFIED_ACCEPTABLE":
            prelim = "PRELIMINARY_ACCEPTABLE"
            action = "Obtain authorized human legal sign-off before training acceptance."
        elif legal == "LICENSE_VERIFIED_WITH_OBLIGATIONS":
            prelim = "PRELIMINARY_ACCEPTABLE_WITH_OBLIGATIONS"
            action = "Approve notice/attribution pack and obtain legal sign-off."
        elif legal == "MIXED_LICENSE_REQUIRES_FILTERING":
            prelim = "FILTERING_REQUIRED"
            if rid == "MINK-SCI-021":
                action = ("Exclude the 20 embedded NEC noncommercial-only files, preserve the "
                          "MIT notice, then obtain legal sign-off.")
            elif rid == "MINK-LOCAL-001":
                action = ("Approve the staged component filter that excludes git/utf8.c "
                          "(GPL-2.0), then obtain legal sign-off.")
            elif rid == "MINK-LOW-006":
                action = ("Approve the staged per-row SPDX allowlist, then obtain legal sign-off.")
            else:
                action = "Approve the staged per-component/per-row filter, then obtain legal sign-off."
        elif legal in ("LICENSE_MISSING", "LICENSE_UNCLEAR"):
            prelim = "NOT_ACCEPTABLE_WITHOUT_NEW_EVIDENCE"
            action = "Exclude unless authoritative license evidence is supplied."
        elif legal == "LICENSE_INCOMPATIBLE":
            prelim = "NOT_ACCEPTABLE"
            action = "Exclude."
        else:
            prelim = "NOT_ACCEPTABLE_NO_DATA"
            action = "Exclude."
        human = acquired and legal != "LICENSE_INCOMPATIBLE" and rid != "MINK-SCI-010"
        rows.append({
            "record_id": rid,
            "dataset_name": mr["dataset_name"],
            "source_family_id": phase_a[rid]["source_family_id"],
            "family_role": reg.get("family_role", ""),
            "prior_selection_status": mr["selection_status"],
            "access_verdict": phase_bc[rid]["access_verdict"],
            "acquired_in_recovery": acquired,
            "license_name": mr["license_name"],
            "license_expression": mr["license_expression"],
            "license_scope": mr["license_scope"],
            "license_confidence": mr["license_confidence"],
            "license_evidence_url": mr["license_evidence_url"],
            "local_evidence_status": ev_status,
            "local_evidence_files": " | ".join(f"{x['path']} [{x['sha256']}]" for x in ev),
            "legal_verdict": legal,
            "commercial_use_status": mr["commercial_use_status"],
            "attribution_obligations": mr["attribution_requirements"],
            "sharealike_obligations": mr["sharealike_requirements"],
            "copyleft_implications": mr["copyleft_implications"],
            "noncommercial_restrictions": mr["noncommercial_restrictions"],
            "unresolved_legal_issues": mr["unresolved_legal_issues"],
            "preliminary_decision": prelim,
            "human_approval_required": human,
            "approval_status": "PENDING" if human else "NOT_APPLICABLE",
            "required_action": action,
            "notes": "No human legal approval was supplied in this mission." if human else "",
        })

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "records": len(rows),
        "acquired_records": sum(1 for r in rows if r["acquired_in_recovery"]),
        "local_evidence_hashed_records": sum(1 for r in rows if r["local_evidence_status"] == "PRIMARY_LOCAL_COPY_HASHED"),
        "remote_claim_only_records": sum(1 for r in rows if r["local_evidence_status"] == "REMOTE_CLAIM_ONLY_NOT_REVERIFIED"),
        "preliminary_decision_counts": dict(Counter(r["preliminary_decision"] for r in rows)),
        "human_approval_required": sum(1 for r in rows if r["human_approval_required"]),
        "approval_status_counts": dict(Counter(r["approval_status"] for r in rows)),
        "legal_verdict_counts": dict(Counter(r["legal_verdict"] for r in rows)),
        "note": "PRELIMINARY_ACCEPTABLE is not legal approval. All 41 acquired, non-format-excluded sources still require an authorized human sign-off.",
    }
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"summary": summary, "local_evidence_hashes": hashes, "records": rows},
                  f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

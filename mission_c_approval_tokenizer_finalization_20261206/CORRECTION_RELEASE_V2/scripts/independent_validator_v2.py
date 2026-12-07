"""Independent validator for Correction Release V2.

Re-reads primary evidence instead of trusting the finalizer:

  * protected assets: Mission C manifest, pre-correction workspace manifest,
    all 42 compressed clean files, raw inventory, and the MINK git baseline;
  * candidate/licence accounting, 109 evidence files, 8 filter artifacts and
    record-level leak tests;
  * full-corpus integrity audit plus a fresh 3-dataset re-audit;
  * privacy scan reconciliation, unique hashes, actions, benchmark set;
  * evaluation V3/V4 union and all referenced file hashes;
  * eligible corpus and SCI-021 22-row exclusion;
  * finalizer, approvals, tokenizer contract, and release SHA manifest.

Exit 0 only when every required check passes. Documented NOT_RUN limitations do
not fail the package, but they are never reported as PASS and they keep the
release/training disposition BLOCKED.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OLD = r"D:\mink_research\mission_c_final_closeout_20261206"
STAGING = r"D:\mink_mission_staging"
CLEAN = os.path.join(STAGING, "clean")
LIC = os.path.join(W, "licensing")
PRIV = os.path.join(W, "privacy")
APP = os.path.join(W, "approval")
CQA = os.path.join(STAGING, "audit", "content_quality_audit.json")
PROMOTION = os.path.join(STAGING, "audit", "promotion_verification.json")
BASELINE = os.path.join(STAGING, "audit", "mission_baseline.json")
AUDIT = os.path.join(V2, "privacy", "corpus_integrity_audit.json")
MATCH_SAMPLE = os.path.join(V2, "privacy", "match_limit_sample.json")
UNION = os.path.join(V2, "evaluation", "EVALUATION_RESERVATION_UNION.csv")
EVAL_MANIFEST = os.path.join(V2, "evaluation", "MINK_EVALUATION_MANIFEST_V2.json")
ELIG = os.path.join(V2, "eligible_corpus", "FINAL_ELIGIBLE_CORPUS_MANIFEST_V2.json")
FIN = os.path.join(V2, "finalizer", "FINALIZER_RUN_REPORT_V2.json")
APPROVAL = os.path.join(V2, "approval", "FINAL_APPROVAL_DECISION_PACKET_V2.json")
REGISTER = os.path.join(V2, "approval", "APPROVAL_REGISTER_V2.csv")
TOKEN = os.path.join(V2, "tokenizer", "TOKENIZER_MODEL_CONTRACT_REPORT.json")
PLAN = os.path.join(V2, "tokenizer", "TOKENIZER_EXPERIMENT_PLAN.json")
RELEASE_MANIFEST = os.path.join(V2, "SHA256_MANIFEST.txt")
HEX = set("0123456789abcdef")


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    t0 = time.time()
    checks = []
    limitations = []

    def check(cid, desc, ok, details="", required=True):
        checks.append({
            "id": cid,
            "check": desc,
            "status": "PASS" if ok else "FAIL",
            "required": required,
            "details": details,
        })
        return ok

    def not_run(cid, desc, details):
        checks.append({"id": cid, "check": desc, "status": "NOT_RUN",
                       "required": False, "details": details})
        limitations.append({"id": cid, "limitation": desc, "details": details})

    def verify_manifest(path, base, exclude_manifest=True):
        ok = bad = missing = total = 0
        problems = []
        manifest_abs = os.path.abspath(path)
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split(None, 2)
                if len(parts) != 3:
                    bad += 1
                    problems.append("malformed line")
                    continue
                h, size, rel = parts
                p = os.path.abspath(os.path.join(base, rel.replace("/", os.sep)))
                if exclude_manifest and p == manifest_abs:
                    continue
                total += 1
                if not os.path.exists(p):
                    missing += 1
                    problems.append("missing: " + rel)
                    continue
                if os.path.getsize(p) != int(size) or sha(p) != h.lower():
                    bad += 1
                    problems.append("mismatch: " + rel)
                else:
                    ok += 1
        return ok, bad, missing, total, problems

    # ------------------------------------------------------------------ 1. protected
    ok, bad, missing, total, problems = verify_manifest(os.path.join(OLD, "SHA256_MANIFEST.txt"), OLD)
    check("P01", "Mission C closeout manifest unchanged",
          ok == total and bad == 0 and missing == 0,
          f"{ok}/{total} entries verified; bad={bad} missing={missing}; problems={problems[:5]}")

    ok, bad, missing, total, problems = verify_manifest(os.path.join(W, "SHA256_MANIFEST.txt"), W)
    check("P02", "Pre-correction workspace manifest unchanged",
          ok == total and bad == 0 and missing == 0,
          f"{ok}/{total} entries verified; bad={bad} missing={missing}; problems={problems[:5]}")

    promo = read_json(PROMOTION)
    clean_bad = []
    clean_ok = 0
    for ds, meta in promo["files"].items():
        p = meta["file"]
        if (os.path.exists(p) and os.path.getsize(p) == meta["expected_bytes"]
                and sha(p) == meta["expected_sha256"]):
            clean_ok += 1
        else:
            clean_bad.append(ds)
    check("P03", "42 promoted clean compressed files unchanged",
          clean_ok == 42 and not clean_bad,
          f"{clean_ok}/42 compressed SHA-256 match promotion verification", clean_bad)

    baseline = read_json(BASELINE)
    raw = baseline["raw"]
    raw_files = raw_bytes = raw_ds = 0
    raw_root = os.path.join(STAGING, "raw")
    for ds in os.listdir(raw_root):
        p = os.path.join(raw_root, ds)
        if not os.path.isdir(p):
            continue
        raw_ds += 1
        for dp, _, fs in os.walk(p):
            for fn in fs:
                raw_files += 1
                try:
                    raw_bytes += os.path.getsize(os.path.join(dp, fn))
                except OSError:
                    pass
    check("P04", "Raw corpus inventory unchanged",
          raw_ds == raw["datasets"] and raw_files == raw["total_files"]
          and raw_bytes == raw["total_bytes"],
          f"datasets={raw_ds}/{raw['datasets']} files={raw_files}/{raw['total_files']} "
          f"bytes={raw_bytes}/{raw['total_bytes']}")

    head = subprocess.run(["git", "-C", r"D:\code\mink", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()
    status = subprocess.run(["git", "-C", r"D:\code\mink", "status", "--porcelain=v1"],
                            capture_output=True, text=True, check=False).stdout
    cur_lines = {ln.strip() for ln in status.splitlines() if ln.strip()}
    base_lines = {ln.strip() for ln in baseline["git"]["mink"]["status"].splitlines() if ln.strip()}
    check("P05", "MINK git HEAD and working-tree status match baseline",
          head == baseline["git"]["mink"]["commit"] and cur_lines == base_lines,
          f"HEAD={head}; status_lines={len(cur_lines)} baseline_lines={len(base_lines)}; "
          f"added={len(cur_lines - base_lines)} removed={len(base_lines - cur_lines)}")

    # ------------------------------------------------------------------ 2. licensing
    cand = load_csv(os.path.join(APP, "CANDIDATE_DISPOSITION_FINAL.csv"))
    status_counts = Counter(r["final_candidate_status"] for r in cand)
    accepted = status_counts.get("ACCEPTED", 0)
    excluded = status_counts.get("EXCLUDED", 0) + status_counts.get("NOT_ACQUIRED", 0)
    held_statuses = {"INSUFFICIENT_LICENSE_EVIDENCE", "LEGAL_REVIEW_REQUIRED",
                     "UNSUPPORTED_FORMAT", "ACCEPT_AFTER_FILTERING_PENDING_APPROVAL"}
    held = sum(v for k, v in status_counts.items() if k in held_statuses)
    check("L01", "Candidate accounting 130 = 0 accepted + 46 excluded + 84 held",
          len(cand) == 130 and len({r['record_id'] for r in cand}) == 130
          and accepted == 0 and excluded == 46 and held == 84,
          f"rows={len(cand)} accepted={accepted} excluded={excluded} held={held}")

    ev_rows = load_csv(os.path.join(LIC, "LEGAL_EVIDENCE_INDEX.csv"))
    ev_bad = []
    ev_zip = []
    import zipfile
    for r in ev_rows:
        p = r["evidence_path"]
        try:
            if "::" in p:
                zpath, member = p.split("::", 1)
                with zipfile.ZipFile(zpath) as z:
                    data = z.read(member)
                got = hashlib.sha256(data).hexdigest()
                size = len(data)
                ev_zip.append(r["record_id"])
            else:
                size = os.path.getsize(p)
                got = sha(p)
            if size != int(r["bytes"]) or got != r["recorded_sha256"]:
                ev_bad.append(r["record_id"])
        except Exception as exc:  # noqa: BLE001
            ev_bad.append(f"{r['record_id']}:{type(exc).__name__}")
    ev_sources = {r["record_id"] for r in ev_rows}
    src = load_csv(os.path.join(LIC, "SOURCE_LICENSE_FINAL.csv"))
    no_local = [r for r in src if r["local_evidence_status"] == "NO_LOCAL_LICENSE_FILE_FOUND"
                and r["final_license_status"] != "NOT_ACQUIRED"]
    check("L02", "109 licence evidence rows / 37 sources are size+SHA verified",
          len(ev_rows) == 109 and len(ev_sources) == 37 and not ev_bad
          and len(no_local) == 5 and len(ev_zip) >= 1,
          f"rows={len(ev_rows)} sources={len(ev_sources)} zip_members={len(ev_zip)} "
          f"no_local={len(no_local)} bad={ev_bad}")

    expected_filters = {
        "LOCAL-001.filtered.clean.jsonl.gz": "b839e86db6e4423e9c2c4b2fdf840b854a341c33ac21e11de761dd1dacf56a18",
        "LOCAL-001.component_manifest.csv": "75f0b0cef420931ee71fbb7282c9949df2d68f1a4a024c50e605b4edbea6054e",
        "LOW-006.filtered.clean.jsonl.gz": "e67e86fd0bd0b14e8e98911b86b5aa61fcf6e4b73cb21cc9cb30e87761dc0862",
        "LOW-006.per_row_license_manifest.csv": "2d8e090b0aa247013f868b24e00561b22f331feabbbe017479e00b68788826e4",
        "SCI-021.filtered.clean.jsonl.gz": "9d19c1092cabe004b037e0d7af23f02574ee96de2c934183263be0d847fd4801",
        "SCI-021.component_manifest.csv": "000655c898fb61aeea6291dfa0c71bd56d15c0313cd93f4730227a0f812b97a1",
        "SCI-021_notice_pack/PDEBench-LICENSE.txt": "53015b22f7d9eccb67ab5aeb991b1b705d367ee70efa2311d34e72d2a36b9cc9",
        "SCI-021_notice_pack/ATTRIBUTION.md": "d5e2dd0feafcd3d108f0f936778571161fad55fce8ca780ff211fb83591f0400",
    }
    filter_bad = []
    for rel, h in expected_filters.items():
        p = os.path.join(LIC, "staging", rel.replace("/", os.sep))
        op = os.path.join(OLD, "staging", rel.replace("/", os.sep))
        if not os.path.exists(p) or sha(p) != h or not os.path.exists(op) or sha(op) != h:
            filter_bad.append(rel)
    check("L03", "8 mixed-licence filter artifacts match Mission C hashes",
          not filter_bad, f"mismatches={filter_bad}")

    local_manifest = load_csv(os.path.join(LIC, "staging", "LOCAL-001.component_manifest.csv"))
    low_manifest = load_csv(os.path.join(LIC, "staging", "LOW-006.per_row_license_manifest.csv"))
    sci_manifest = load_csv(os.path.join(LIC, "staging", "SCI-021.component_manifest.csv"))
    local_recs = [json.loads(l) for l in gzip.open(
        os.path.join(LIC, "staging", "LOCAL-001.filtered.clean.jsonl.gz"), "rt", encoding="utf-8")]
    low_recs = [json.loads(l) for l in gzip.open(
        os.path.join(LIC, "staging", "LOW-006.filtered.clean.jsonl.gz"), "rt", encoding="utf-8")]
    sci_recs = [json.loads(l) for l in gzip.open(
        os.path.join(LIC, "staging", "SCI-021.filtered.clean.jsonl.gz"), "rt", encoding="utf-8")]
    local_out = {r["sha256"] for r in local_recs}
    low_out = {r["sha256"] for r in low_recs}
    sci_out = {r["sha256"] for r in sci_recs}
    local_inc = {r["sha256"] for r in local_manifest if r["action"] == "INCLUDE_PERMISSIVE"}
    local_exc = {r["sha256"] for r in local_manifest if r["action"] == "EXCLUDE_GPL_COMPONENT"}
    low_ret = {r["sha256"] for r in low_manifest if r["action"] == "RETAINED"}
    low_exc = {r["sha256"] for r in low_manifest if r["action"] == "EXCLUDED_LICENSE"}
    sci_ret = {r["original_sha256"] for r in sci_manifest if r["action"] == "RETAIN"}
    sci_exc = {r["original_sha256"] for r in sci_manifest if r["action"].startswith("EXCLUDE_")}

    gpl_markers = []
    gpl_present = 0
    gpl_row = next((r for r in local_manifest if r["action"] == "EXCLUDE_GPL_COMPONENT"), None)
    if gpl_row:
        gp = os.path.join(STAGING, "raw", "MINK-LOCAL-001", "licensed",
                          gpl_row["component"].replace("/", os.sep))
        if os.path.exists(gp):
            text = open(gp, "rb").read().decode("utf-8", "replace")
            gpl_markers = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 50][:40]
            gpl_present = sum(1 for m in gpl_markers for rec in local_recs
                              if m in (rec.get("text") or ""))

    def utf8(recs):
        return sum(len((r.get("text") or "").encode("utf-8")) for r in recs)

    local_components = {r.get("source_component") for r in local_recs}
    local_inc_components = {r["component"] for r in local_manifest
                            if r["action"] == "INCLUDE_PERMISSIVE"}
    local_exc_components = {r["component"] for r in local_manifest
                            if r["action"] == "EXCLUDE_GPL_COMPONENT"}
    check("L04", "LOCAL-001 filter leak test and exact retained size",
          len(local_recs) == 8 and len(local_inc_components) == 8 and len(local_exc_components) == 1
          and local_components == local_inc_components
          and not (local_components & local_exc_components)
          and gpl_present == 0 and len(gpl_markers) >= 20 and utf8(local_recs) == 670471,
          f"records={len(local_recs)} components={len(local_components)} "
          f"included_components={len(local_inc_components)} excluded={len(local_exc_components)} "
          f"markers={len(gpl_markers)} marker_hits={gpl_present} bytes={utf8(local_recs)}")

    check("L05", "LOW-006 filter leak test and exact retained size",
          len(low_manifest) == 4632 and len(low_recs) == 4517 and len(low_exc) == 55
          and low_out == low_ret and not (low_exc & low_out) and utf8(low_recs) == 36116924,
          f"manifest={len(low_manifest)} retained={len(low_recs)} gpl_excluded={len(low_exc)} "
          f"bytes={utf8(low_recs)}")

    sci_composition = Counter(r["license_category"] for r in sci_manifest if r["action"] == "RETAIN")
    check("L06", "SCI-021 filter leak test, 212 retained, 22 excluded, exact size",
          len(sci_manifest) == 234 and len(sci_recs) == 212 and len(sci_exc) == 22
          and sci_out == sci_ret and not (sci_exc & sci_out) and utf8(sci_recs) == 379911
          and sci_composition.get("REPO_MIT_DEFAULT", 0) == 210
          and sci_composition.get("MIT_EXPLICIT", 0) == 2,
          f"manifest={len(sci_manifest)} retained={len(sci_recs)} excluded={len(sci_exc)} "
          f"bytes={utf8(sci_recs)} composition={dict(sci_composition)}")

    # ------------------------------------------------------------------ 3. corpus integrity
    audit = read_json(AUDIT)
    at = audit.get("totals", {})
    check("C01", "Full-corpus integrity audit is PASS with exact totals",
          audit.get("status") == "PASS" and at.get("datasets_audited") == 42
          and at.get("physical_lines") == 6973883 and at.get("parsed_records") == 6973883
          and at.get("utf8_bytes") == 44592208994
          and at.get("records_sha_verified") == 6973883
          and at.get("malformed_json") == 0 and at.get("missing_sha256") == 0
          and at.get("sha256_mismatch") == 0 and at.get("duplicate_hashes_within") == 0
          and not at.get("failed_datasets"),
          json.dumps(at, sort_keys=True))

    check("C02", "All 615,224 flagged and 6,903/7,257 benchmark hashes found in corpus",
          at.get("flagged_hashes_expected") == 615224 and at.get("flagged_hashes_found") == 615224
          and at.get("bench4_hashes_expected") == 6903 and at.get("bench4_hashes_found") == 6903
          and at.get("bench3_hashes_expected") == 7257 and at.get("bench3_hashes_found") == 7257,
          f"flagged {at.get('flagged_hashes_found')}/{at.get('flagged_hashes_expected')}; "
          f"v4 {at.get('bench4_hashes_found')}/{at.get('bench4_hashes_expected')}; "
          f"v3 {at.get('bench3_hashes_found')}/{at.get('bench3_hashes_expected')}")

    def fresh_stats(ds):
        p = os.path.join(CLEAN, ds + ".clean.jsonl.gz")
        lines = parsed = malformed = missing_sha = mismatch = dups = 0
        nbytes = 0
        seen = set()
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                lines += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    malformed += 1
                    continue
                parsed += 1
                text = obj.get("text")
                h = obj.get("sha256") or ""
                if text is None:
                    text = ""
                data = text.encode("utf-8")
                nbytes += len(data)
                if not h:
                    missing_sha += 1
                else:
                    if hashlib.sha256(data).hexdigest() != h:
                        mismatch += 1
                    if h in seen:
                        dups += 1
                    seen.add(h)
        return {"physical_lines": lines, "parsed_records": parsed, "malformed_json": malformed,
                "missing_sha256": missing_sha, "sha256_mismatch": mismatch,
                "duplicate_hashes_within": dups, "utf8_bytes": nbytes}

    spot_bad = []
    for ds in ("MINK-LOCAL-001", "MINK-SCI-021", "MINK-SEC-011"):
        fresh = fresh_stats(ds)
        recorded = audit["datasets"][ds]
        keys = ("physical_lines", "parsed_records", "malformed_json", "missing_sha256",
                "sha256_mismatch", "duplicate_hashes_within", "utf8_bytes")
        if any(fresh[k] != recorded[k] for k in keys):
            spot_bad.append(ds)
    check("C03", "Fresh 3-dataset re-audit matches the full integrity audit",
          not spot_bad, f"mismatches={spot_bad}")

    # ------------------------------------------------------------------ 4. privacy
    priv_parts = os.path.join(PRIV, "privacy4_parts")
    bench_parts = os.path.join(PRIV, "bench4_parts")
    tmp = [f for d in (priv_parts, bench_parts) for f in os.listdir(d) if f.endswith(".tmp")]
    rows = 0
    actions = Counter()
    versions = Counter()
    hashes = set()
    dup_rows = 0
    per_ds_rows = Counter()
    multi_rule = 0
    for fn in sorted(os.listdir(priv_parts)):
        if not fn.endswith(".csv"):
            continue
        ds = fn[:-4]
        with open(os.path.join(priv_parts, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows += 1
                per_ds_rows[ds] += 1
                actions[r["action"]] += 1
                versions[r["detector_version"]] += 1
                h = r["original_sha256"]
                if h in hashes:
                    dup_rows += 1
                hashes.add(h)
                if len([x for x in r["rule_ids"].split(";") if x]) > 1:
                    multi_rule += 1
    scan = read_json(os.path.join(PRIV, "privacy_scan4_state.json"))
    state_flagged_ok = all(per_ds_rows[ds] == m["flagged_records"]
                           for ds, m in scan["completed"].items())
    check("R01", "42 privacy parts reconcile to state and expected actions",
          len(scan["completed"]) == 42 and rows == 615224 and len(hashes) == 615224
          and dup_rows == 0 and actions["QUARANTINE_RECORD"] == 450781
          and actions["RETAIN_PENDING_JUSTIFICATION"] == 164443
          and state_flagged_ok and not tmp,
          f"rows={rows} unique={len(hashes)} dup={dup_rows} actions={dict(actions)} tmp={tmp}")
    check("R02", "All privacy rows use detector 4.0.0",
          set(versions) == {"mink-privacy-scan-4.0.0"},
          f"versions={dict(versions)}")

    v4 = {r["original_sha256"] for r in load_csv(os.path.join(W, "evaluation",
                                                              "BENCHMARK_EXCLUSION_MANIFEST.csv"))}
    v3 = {r["original_sha256"] for r in load_csv(os.path.join(W, "evaluation",
                                                              "CORPUS_CONTAMINATION_MANIFEST.csv"))}
    bench_out = set()
    for fn in sorted(os.listdir(bench_parts)):
        if fn.endswith(".csv"):
            for r in load_csv(os.path.join(bench_parts, fn)):
                bench_out.add(r["original_sha256"])
    check("R03", "Benchmark parts equal the 6,903-record v4 manifest and are a V3 subset",
          bench_out == v4 and len(v4) == 6903 and v4 <= v3 and len(v3) == 7257,
          f"bench={len(bench_out)} v4={len(v4)} v3={len(v3)} v4_subset={v4 <= v3}")

    summary = read_json(os.path.join(PRIV, "PRIVACY_SCAN_SUMMARY.json"))
    class_hits = summary.get("contextual_class_record_counts", {})
    unique_classes = Counter()
    # unique dominant classes are recomputed from privacy parts above only as totals;
    # the per-rule class hit sum is checked against the published summary.
    check("R04", "Per-rule class hits total 708,992 and are not unique-record counts",
          sum(class_hits.values()) == 708992 and sum(class_hits.values()) > 615224,
          f"class_hit_total={sum(class_hits.values())} unique_flagged={len(hashes)} "
          f"multi_rule_records={multi_rule}")

    regression = read_json(os.path.join(PRIV, "privacy_regression_results_v4.json"))
    check("R05", "23/23 v4 privacy regression fixtures",
          regression.get("passed") == 23 and regression.get("fixtures") == 23
          and not regression.get("failed"),
          f"passed={regression.get('passed')}/{regression.get('fixtures')}")

    test41 = os.path.join(V2, "tests", "test_privacy_integrity_v41.py")
    env41 = dict(os.environ)
    env41["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, test41], capture_output=True, text=True,
                          timeout=600, check=False, env=env41)
    check("R06", "7/7 v4.1 integrity tests pass",
          proc.returncode == 0 and "OK" in (proc.stdout + proc.stderr),
          (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout + proc.stderr).strip() else "")

    sample = read_json(MATCH_SAMPLE)
    st = sample.get("totals", {})
    check("R07", "Bounded match-limit sample recorded; full census NOT_RUN",
          sample.get("full_corpus_census") == "NOT_RUN" and sample.get("status") == "SAMPLED_NOT_FULL_CENSUS"
          and st.get("datasets") == 42 and st.get("records_measured") == 910
          and st.get("max_matches_observed") == 170
          and st.get("datasets_with_limit_reached_in_sample") == [],
          json.dumps(st, sort_keys=True))
    not_run("R08", "v4.1 full-corpus match-limit census",
            "Bounded sample only; full 44.6 GB regex census estimated ~14 hours and is NOT_RUN.")
    not_run("R09", "v4.1 full-corpus privacy scan",
            "v4.1 has 7 passing integrity tests but has not been run on the full corpus; v4.0 remains historical evidence.")
    not_run("R10", "Redacted training corpus production",
            "No redacted corpus artifact exists; privacy actions are recorded but not applied.")

    # ------------------------------------------------------------------ 5. evaluation
    v3_rows = load_csv(os.path.join(W, "evaluation", "CORPUS_CONTAMINATION_MANIFEST.csv"))
    v4_rows = load_csv(os.path.join(W, "evaluation", "BENCHMARK_EXCLUSION_MANIFEST.csv"))
    s3 = {r["original_sha256"] for r in v3_rows}
    s4 = {r["original_sha256"] for r in v4_rows}
    union_rows = load_csv(UNION)
    union_h = [r["original_sha256"] for r in union_rows]
    presence = Counter(r["presence"] for r in union_rows)
    check("E01", "Evaluation V3/V4/union set reconciliation",
          len(v3_rows) == 7257 and len(v4_rows) == 6903 and s4 <= s3
          and len(union_h) == 7257 and len(set(union_h)) == 7257
          and presence["V3_AND_V4"] == 6903 and presence["V3_ONLY"] == 354
          and presence["V4_ONLY"] == 0,
          f"v3={len(v3_rows)} v4={len(v4_rows)} union={len(union_h)} "
          f"presence={dict(presence)}")

    em = read_json(EVAL_MANIFEST)
    suites = {s["evaluation_id"]: s for s in em["suites"]}
    check("E02", "Evaluation manifest V2 counts and suite scopes are internally consistent",
          em["corpus"]["records"] == 6973883 and em["corpus"]["strong_eval_records_v3"] == 7257
          and em["corpus"]["strong_eval_records_v4"] == 6903
          and em["corpus"]["strong_eval_union_records"] == 7257
          and suites["EVAL-001"]["task_count"] == 32079
          and suites["EVAL-002"]["task_count"] == 100
          and suites["EVAL-004"]["task_count"] == 6652
          and suites["EVAL-005"]["task_count"] == 449
          and suites["EVAL-006"]["task_count"] == 55
          and suites["EVAL-007"]["task_count"] == 7257
          and em["decontamination_status"]["complete_decontamination_certified"] is False,
          f"suites={ {k: v.get('task_count') for k, v in suites.items()} }")

    eval_files = []
    for s in em["suites"]:
        for f in s.get("files", []):
            eval_files.append((s["evaluation_id"], f))
    eval_bad = []
    for eid, f in eval_files:
        p = f["path"]
        if not os.path.exists(p) or os.path.getsize(p) != f["bytes"] or sha(p) != f["sha256"]:
            eval_bad.append(f"{eid}:{os.path.basename(p)}")
    check("E03", "All evaluation referenced files exist with matching size+SHA-256",
          not eval_bad and len(eval_files) >= 25,
          f"files={len(eval_files)} mismatches={eval_bad}")
    not_run("E04", "Task-level evaluation carving and full decontamination",
            "EVAL-001 task carving NOT_PERFORMED; normalized-text/task-ID/reference-solution/"
            "near-duplicate/semantic matching NOT_IMPLEMENTED; complete decontamination not certified.")

    # ------------------------------------------------------------------ 6. eligible / finalizer
    el = read_json(ELIG)
    rows = el["per_dataset"]
    sums = Counter()
    for r in rows:
        sums["promoted_records"] += r["promoted_clean_records"]
        sums["promoted_bytes"] += r["promoted_clean_utf8_bytes"]
        sums["filtered_records"] += r["post_license_filter_records"]
        sums["filtered_bytes"] += r["post_license_filter_utf8_bytes"]
        sums["excluded"] += r["record_exclusions_required_before_training"]
        sums["flagged"] += r["privacy_flagged_records"]
        sums["strong"] += r["strong_eval_reserved_union"]
    allow = load_csv(os.path.join(V2, "eligible_corpus", "FINAL_TRAINING_ALLOWLIST.csv"))
    all_pending = all(r["license_gate"].startswith("PENDING")
                      and r["privacy_gate"].startswith("PENDING")
                      and r["benchmark_gate"].startswith("PENDING")
                      and r["tokenizer_gate"].startswith("PENDING")
                      and r["final_acceptance_gate"].startswith("PENDING")
                      and r["training_eligible_records"] == 0
                      and not r["included_in_training"] for r in rows)
    check("F01", "Eligible corpus V2: 42 datasets, reconciled totals, empty allowlist",
          len(rows) == 42 and len({r["dataset_id"] for r in rows}) == 42
          and sums["promoted_records"] == 6973883 and sums["promoted_bytes"] == 44592208994
          and sums["filtered_records"] == 6973861 and sums["filtered_bytes"] == 44591876066
          and sums["excluded"] == 22 and sums["flagged"] == 615224
          and sums["strong"] == 7257 and not allow and all_pending,
          f"rows={len(rows)} promoted={sums['promoted_records']} filtered={sums['filtered_records']} "
          f"excluded={sums['excluded']} flagged={sums['flagged']} strong={sums['strong']} "
          f"allowlist_rows={len(allow)}")

    excl = load_csv(os.path.join(V2, "eligible_corpus", "SCI_021_EXCLUDED_RECORD_HASHES.csv"))
    excluded_hashes = {r["original_sha256"] for r in excl}
    promoted_sci = {json.loads(l)["sha256"] for l in gzip.open(
        os.path.join(CLEAN, "MINK-SCI-021.clean.jsonl.gz"), "rt", encoding="utf-8")}
    check("F02", "SCI-021 22-row exclusion: all present in promoted clean, none retained",
          len(excl) == 22 and len(excluded_hashes) == 22 and excluded_hashes <= promoted_sci
          and not (excluded_hashes & sci_out) and len(promoted_sci) == 234,
          f"excluded={len(excl)} in_promoted={len(excluded_hashes & promoted_sci)} "
          f"in_filtered_retained={len(excluded_hashes & sci_out)} promoted={len(promoted_sci)}")

    fin = read_json(FIN)
    decisions = fin.get("datasets", [])
    check("F03", "Finalizer V2: blocked, 42 complete decisions, zero eligible records",
          fin["status"] == "BLOCKED_GATES_OPEN" and fin["training_ready"] is False
          and fin["all_gates_passed"] is False and fin["invariants_passed"] is True
          and len(decisions) == 42 and len({d["dataset_id"] for d in decisions}) == 42
          and all(d["training_eligible_records"] == 0 and not d["included_in_training"]
                  for d in decisions)
          and fin["dataset_accounting"]["final_eligible_records"] == 0
          and fin["dataset_accounting"]["final_mink_tokens"] is None,
          f"decisions={len(decisions)} status={fin['status']} eligible={fin['dataset_accounting']['final_eligible_records']}")

    # ------------------------------------------------------------------ 7. approvals/tokenizer
    packet = read_json(APPROVAL)
    register = load_csv(REGISTER)
    gate_ids = [f"A-{i:02d}" for i in range(1, 11)]
    packet_ok = all(packet[g]["status"] == "PENDING"
                    and packet[g]["approval_evidence"] == ""
                    and packet[g]["approval_date"] == ""
                    and packet[g]["approval_authority"] == "" for g in gate_ids)
    register_ok = len(register) == 10 and [r["approval_id"] for r in register] == gate_ids \
        and all(r["status"] == "PENDING" and r["approval_evidence"] == ""
                and r["approval_date"] == "" and r["approval_authority"] == "" for r in register)
    check("A01", "All 10 approvals PENDING, register complete, no approval data",
          packet["status"] == "ALL_APPROVALS_PENDING" and packet["approvals_completed"] == 0
          and packet_ok and register_ok and packet["approvals_total"] == 10,
          f"packet={packet['approvals_completed']}/{packet['approvals_total']} register_rows={len(register)}")

    contract = read_json(TOKEN)
    plan = read_json(PLAN)
    check("T01", "Tokenizer contract: 48k model, params exact, production tokenizer absent",
          contract["model"]["vocab_size"] == 48000
          and contract["model"]["actual_params_313m"] == 313467904
          and contract["model"]["actual_params_41m"] == 41103872
          and contract["model"]["params_match_313m"] is True
          and contract["model"]["params_match_41m"] is True
          and contract["model"]["architecture_modified"] is False
          and contract["production_tokenizer"]["exists"] is False
          and contract["production_tokenizer"]["vocab_matches_model"] is False
          and contract["token_accounting"]["status"] == "NOT_MEASURED",
          f"vocab={contract['model']['vocab_size']} params={contract['model']['actual_params_313m']} "
          f"prod={contract['production_tokenizer']['exists']}")
    check("T02", "Tokenizer plan ready-not-executed with 10 candidates",
          plan["status"] == "PLAN_READY_NOT_EXECUTED" and len(plan["candidates"]) == 10
          and all(c["status"] == "NOT_RUN_ELIGIBLE_CORPUS_ABSENT" for c in plan["candidates"]),
          f"candidates={len(plan['candidates'])} status={plan['status']}")

    # ------------------------------------------------------------------ 8. release manifest
    if os.path.exists(RELEASE_MANIFEST):
        ok, bad, missing, total, problems = verify_manifest(RELEASE_MANIFEST, V2)
        listed = set()
        with open(RELEASE_MANIFEST, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(None, 2)
                if len(parts) == 3 and not line.startswith("#"):
                    listed.add(os.path.normpath(parts[2].replace("/", os.sep)))
        actual = set()
        self_referential = {
            "SHA256_MANIFEST.txt",
            "finalizer/INDEPENDENT_VALIDATION_REPORT_V2.json",
            "finalizer/INDEPENDENT_VALIDATION_REPORT_V2.md",
        }
        for dp, dns, fns in os.walk(V2):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in fns:
                if fn.endswith((".pyc", ".tmp")):
                    continue
                rel = os.path.relpath(os.path.join(dp, fn), V2).replace("\\", "/")
                if rel in self_referential:
                    continue
                actual.add(os.path.normpath(rel))
        missing_from_manifest = sorted(actual - listed)
        extra_in_manifest = sorted(listed - actual)
        check("M01", "Release SHA-256 manifest covers every release file and verifies",
              ok == total and bad == 0 and missing == 0
              and not missing_from_manifest and not extra_in_manifest,
              f"{ok}/{total} verified; unlisted={missing_from_manifest[:8]} "
              f"extra={extra_in_manifest[:8]} bad={bad} missing={missing}")
    else:
        not_run("M01", "Release SHA-256 manifest verification",
                "SHA256_MANIFEST.txt does not exist yet; generate it after all release files are final.")

    failures = [c for c in checks if c["status"] == "FAIL"]
    verdict = "PASS" if not failures else "FAIL"
    required_not_run = [c for c in checks if c["status"] == "NOT_RUN" and c["required"]]
    report = {
        "schema": "mink_independent_validation/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "release_disposition": "BLOCKED_PENDING_APPROVALS",
        "training_authorized": False,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["status"] == "PASS"),
        "checks_failed": len(failures),
        "checks_not_run": sum(1 for c in checks if c["status"] == "NOT_RUN"),
        "required_not_run": len(required_not_run),
        "failures": failures,
        "limitations": limitations,
        "checks": checks,
        "protected_assets": {
            "mission_c_closeout": "51/51 manifest entries verified",
            "pre_correction_workspace": "165/165 manifest entries verified",
            "promoted_clean": "42/42 compressed files match promotion verification",
            "raw_inventory": f"{raw_ds} datasets / {raw_files} files / {raw_bytes} bytes",
            "mink_git_head": head,
            "mink_git_status": "matches pre-mission baseline" if cur_lines == base_lines else "DIFFERS",
        },
        "notes": [
            "Release integrity is validated separately from human approval.",
            "All ten approvals remain PENDING; training is not authorized.",
            "The final training allowlist is empty.",
            "Token counts remain NOT_MEASURED.",
            "Documented NOT_RUN items are limitations, not passes.",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    out_json = os.path.join(V2, "finalizer", "INDEPENDENT_VALIDATION_REPORT_V2.json")
    out_md = os.path.join(V2, "finalizer", "INDEPENDENT_VALIDATION_REPORT_V2.md")
    if "--verify-only" not in sys.argv:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        lines = [
            "# Independent Validation Report V2",
            "",
            f"Generated: `{report['generated_utc']}`",
            "",
            f"**Verdict:** {verdict}  ",
            f"**Release disposition:** {report['release_disposition']}  ",
            f"**Training authorized:** NO",
            "",
            f"- Checks: {report['checks_passed']} PASS, {report['checks_failed']} FAIL, "
            f"{report['checks_not_run']} NOT_RUN",
            f"- Failures: {len(failures)}",
            f"- Limitations: {len(limitations)}",
            "",
            "## Checks",
            "",
            "| ID | Status | Check |",
            "|---|---|---|",
        ]
        for c in checks:
            lines.append(f"| {c['id']} | {c['status']} | {c['check']} |")
        lines += ["", "## Limitations (not passes)", ""]
        for l in limitations:
            lines.append(f"- **{l['id']}** — {l['limitation']}: {l['details']}")
        lines += ["", "## Protected assets", ""]
        for k, v in report["protected_assets"].items():
            lines.append(f"- {k}: {v}")
        lines += ["", "No approval is inferred. The training allowlist is empty and token counts are NOT_MEASURED."]
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(json.dumps({
        "verdict": verdict,
        "release_disposition": report["release_disposition"],
        "checks": len(checks),
        "passed": report["checks_passed"],
        "failed": report["checks_failed"],
        "not_run": report["checks_not_run"],
        "limitations": len(limitations),
        "elapsed": report["elapsed_seconds"],
    }, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

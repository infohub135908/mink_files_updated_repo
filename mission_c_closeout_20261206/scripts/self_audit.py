"""Self-audit of the Mission C closeout package.

Recomputes the headline numbers from the delivered artifacts and fails loudly on any
inconsistency or any accidental claim of training readiness.
"""
from __future__ import annotations

import csv
import json
import os
import sys

ROOT = r"D:\mink_research\mission_c_final_closeout_20261206"

DELIVERABLES = [
    "MISSION_C_CLOSEOUT_REPORT.md",
    "CANDIDATE_DISPOSITION_RECONCILIATION.csv",
    "LICENSING_EVIDENCE_MATRIX.csv",
    "LEGAL_REVIEW_PACKAGE.md",
    "LOCAL_001_COMPONENT_FILTER_REPORT.md",
    "LOW_006_PER_ROW_LICENSE_REPORT.md",
    "SCI_021_ATTRIBUTION_VERIFICATION.md",
    "PII_PRIVACY_POLICY.md",
    "PII_SCAN_SUMMARY.json",
    "PII_REDACTION_MANIFEST.csv",
    "BENCHMARK_CONTAMINATION_REPORT.md",
    "BENCHMARK_EXCLUSION_MANIFEST.csv",
    "SCI_010_FINAL_DISPOSITION.md",
    "TOKENIZER_CANDIDATE_COMPARISON.csv",
    "TOKENIZER_FINALIZATION_REPORT.md",
    "MINK_TOKENIZER_MANIFEST.json",
    "MINK_TOKEN_ACCOUNTING.json",
    "MINK_TOKEN_ACCOUNTING.csv",
    "MODEL_TOKENIZER_CONTRACT_REPORT.md",
    "FINAL_CORPUS_MANIFEST.json",
    "FINAL_CORPUS_README.md",
    "FINALIZER_RUN_REPORT.md",
    "INDEPENDENT_VALIDATION_REPORT.md",
    "HUMAN_APPROVAL_REGISTER.csv",
    "FINAL_MISSION_C_VERDICT.md",
]

ok = True
results = []


def check(name, cond, detail=""):
    global ok
    results.append((name, bool(cond), detail))
    if not cond:
        ok = False


# 1. file presence
missing = [d for d in DELIVERABLES if not os.path.exists(os.path.join(ROOT, d))]
check("26 deliverables present", not missing, f"missing={missing}")
check("SHA256_MANIFEST.txt present", os.path.exists(os.path.join(ROOT, "SHA256_MANIFEST.txt")))

# 2. candidate reconciliation
with open(os.path.join(ROOT, "CANDIDATE_DISPOSITION_RECONCILIATION.csv"),
          encoding="utf-8", newline="") as f:
    cand = list(csv.DictReader(f))
check("candidate rows = 130", len(cand) == 130, f"got {len(cand)}")
ids = [r["record_id"] for r in cand]
check("candidate ids unique", len(set(ids)) == 130, f"unique {len(set(ids))}")
accepted = sum(1 for r in cand if r["candidate_status"] == "ACCEPTED")
check("accepted = 0", accepted == 0, f"accepted {accepted}")
families = {r["source_family_id"] for r in cand}
check("source families = 100", len(families) == 100, f"families {len(families)}")
acquired = sum(1 for r in cand if r["acquired_in_recovery"] == "True")
check("acquired = 42", acquired == 42, f"acquired {acquired}")

# 3. licence matrix
with open(os.path.join(ROOT, "LICENSING_EVIDENCE_MATRIX.csv"),
          encoding="utf-8", newline="") as f:
    lic = list(csv.DictReader(f))
check("licence rows = 130", len(lic) == 130, f"got {len(lic)}")
acq = [r for r in lic if r["acquired_in_recovery"] == "True"]
check("licence acquired = 42", len(acq) == 42, f"got {len(acq)}")
pending = [r for r in acq if r["human_approval_required"] == "True"]
check("licence human approvals pending = 41", len(pending) == 41, f"got {len(pending)}")
formed = sum(1 for r in lic if r["preliminary_decision"].startswith("PRELIMINARY_ACCEPTABLE")
             or r["preliminary_decision"].startswith("FILTERING_REQUIRED")
             or r["preliminary_decision"].startswith("LICENSE_EVIDENCE_ACCEPTABLE"))
check("no licence row marked approved", all("APPROVED" not in (r["approval_status"] or "") for r in lic))

# 4. corpus manifest
m = json.load(open(os.path.join(ROOT, "FINAL_CORPUS_MANIFEST.json"), encoding="utf-8"))
check("manifest accepted = 0", m["accepted_datasets"] == 0, str(m["accepted_datasets"]))
check("manifest acquired = 42", m["acquired_datasets"] == 42, str(m["acquired_datasets"]))
check("manifest non-empty = 41", m["non_empty_datasets"] == 41, str(m["non_empty_datasets"]))
check("manifest records = 6973883", m["records"] == 6973883, str(m["records"]))
check("manifest utf8 = 44592208994", m["utf8_bytes"] == 44592208994, str(m["utf8_bytes"]))
check("manifest tokens null", m["mink_tokens"] is None, str(m["mink_tokens"]))
check("manifest entries = 43", len(m["datasets"]) == 43, str(len(m["datasets"])))
check("manifest none included", all(e["included_in_training_corpus"] is False
                                    for e in m["datasets"]))

# 5. token accounting
a = json.load(open(os.path.join(ROOT, "MINK_TOKEN_ACCOUNTING.json"), encoding="utf-8"))
check("accounting status NOT_MEASURED", a["status"] == "NOT_MEASURED", a["status"])
check("accounting tokens null", a["totals"]["mink_tokens"] is None)
check("accounting records match", a["totals"]["records"] == 6973883)
check("accounting bytes match", a["totals"]["utf8_bytes"] == 44592208994)
with open(os.path.join(ROOT, "MINK_TOKEN_ACCOUNTING.csv"), encoding="utf-8", newline="") as f:
    acct_rows = list(csv.DictReader(f))
check("accounting csv rows = 43", len(acct_rows) == 43, str(len(acct_rows)))

# 6. PII summary
p = json.load(open(os.path.join(ROOT, "PII_SCAN_SUMMARY.json"), encoding="utf-8"))
check("pii datasets = 42", p["corpus"]["datasets"] == 42, str(p["corpus"]["datasets"]))
check("pii records match", p["corpus"]["records"] == 6973883)
check("pii bytes match", p["corpus"]["utf8_bytes"] == 44592208994)
check("pii scanned full = 6973883", p["totals"]["records_scanned_full_census"] == 6973883)
check("pii sampled > 0", p["totals"]["records_contextually_classified"] > 0)
check("pii per-dataset = 42", len(p["per_dataset"]) == 42, str(len(p["per_dataset"])))

# 7. benchmark manifest exists with header
bp = os.path.join(ROOT, "BENCHMARK_EXCLUSION_MANIFEST.csv")
check("benchmark manifest exists", os.path.exists(bp))
if os.path.exists(bp):
    with open(bp, encoding="utf-8", newline="") as f:
        brows = list(csv.reader(f))
    check("benchmark manifest has header", len(brows) >= 1, str(len(brows)))
    check("benchmark rows = strong records",
          len(brows) - 1 == p["totals"]["strong_eval_records"],
          f"{len(brows)-1} vs {p['totals']['strong_eval_records']}")

# 8. approval register
with open(os.path.join(ROOT, "HUMAN_APPROVAL_REGISTER.csv"),
          encoding="utf-8", newline="") as f:
    reg = list(csv.DictReader(f))
check("approval register 10 rows", len(reg) == 10, str(len(reg)))
check("all approvals PENDING", all(r["status"] == "PENDING" for r in reg),
      str({r["status"] for r in reg}))

# 9. tokenizer comparison grid
with open(os.path.join(ROOT, "TOKENIZER_CANDIDATE_COMPARISON.csv"),
          encoding="utf-8", newline="") as f:
    comp = list(csv.DictReader(f))
grid = [r for r in comp if int(r["vocab_size"]) in (8192, 16384, 24576, 32768, 48000)
        and r["algorithm"] in ("byte_bpe", "byte_unigram")]
check("tokenizer grid = 10 points", len(grid) == 10, str(len(grid)))
check("tokenizer no production-ready point",
      all(r["eligible_for_production"] == "NO" for r in comp))

# 10. finalizer corpus CSV header-only
with open(os.path.join(ROOT, "finalizer_run", "MINK_FINAL_UNIQUE_DATASET_CORPUS.csv"),
          encoding="utf-8", newline="") as f:
    rows = list(csv.reader(f))
check("final corpus csv header-only", len(rows) == 1, f"lines {len(rows)}")

# 11. verdict wording must be the conditional verdict, never an unconditional close
for d in ("MISSION_C_CLOSEOUT_REPORT.md", "FINAL_MISSION_C_VERDICT.md"):
    txt = open(os.path.join(ROOT, d), encoding="utf-8").read()
    check(f"{d} states conditional verdict",
          "TECHNICAL CLOSEOUT COMPLETE" in txt)
    check(f"{d} states not training-ready",
          ("NOT READY" in txt) or ("not approved for training" in txt.lower()) or
          ("NOT_MEASURED" in txt))
    # The closed verdict must never be a top-level heading (i.e. the asserted verdict).
    for line in txt.splitlines():
        if line.startswith("#") and "MISSION C CLOSED" in line:
            check(f"{d} closed-verdict is not a heading", False, line[:80])

print("=" * 78)
for name, good, detail in results:
    print(("PASS " if good else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
print("=" * 78)
print("RESULT:", "ALL CHECKS PASS" if ok else "FAILURES PRESENT")
print(f"checks={len(results)} passed={sum(1 for _,g,_ in results if g)}")
sys.exit(0 if ok else 1)

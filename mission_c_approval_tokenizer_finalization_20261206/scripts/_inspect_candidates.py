import csv
from collections import Counter
p = r"D:\mink_research\mission_c_final_closeout_20261206\CANDIDATE_DISPOSITION_RECONCILIATION.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))
print("rows", len(rows))
print("unique record_id", len({r["record_id"] for r in rows}))
print("acquired True", sum(1 for r in rows if r["acquired_in_recovery"] == "True"))
print("status counts", dict(Counter(r["candidate_status"] for r in rows)))
print("access_verdict counts", dict(Counter(r["access_verdict"] for r in rows)))
print("pipeline_disposition", dict(Counter(r["pipeline_disposition"] for r in rows)))
print("\nacquired rows by status:")
for r in rows:
    if r["acquired_in_recovery"] == "True":
        print(f'  {r["record_id"]:16s} {r["candidate_status"]:28s} {r["legal_verdict"]:34s} {r["license_expression"][:50]}')
print("\n--- non-acquired status sample ---")
for r in rows:
    if r["acquired_in_recovery"] != "True":
        pass
print(dict(Counter((r["candidate_status"], r["acquired_in_recovery"]) for r in rows)))

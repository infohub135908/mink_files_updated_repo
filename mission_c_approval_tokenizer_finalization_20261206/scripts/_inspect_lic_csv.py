import csv
p = r"D:\mink_research\mission_c_final_closeout_20261206\LICENSING_EVIDENCE_MATRIX.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))
print("rows", len(rows))
print("columns", list(rows[0].keys()))
from collections import Counter
print("preliminary_decision", dict(Counter(r["preliminary_decision"] for r in rows)))
print("human_approval_required", dict(Counter(r["human_approval_required"] for r in rows)))
print("acquired", dict(Counter(r["acquired_in_recovery"] for r in rows)))
print("local_evidence_status", dict(Counter(r["local_evidence_status"] for r in rows)))

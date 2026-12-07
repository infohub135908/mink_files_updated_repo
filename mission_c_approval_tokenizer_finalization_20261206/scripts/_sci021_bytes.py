import csv, json, os
W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
p = os.path.join(W, "licensing", "staging", "SCI-021.component_manifest.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
from collections import Counter
c = Counter(r["action"] for r in rows)
print(c)
exc = [r for r in rows if r["action"] != "RETAIN"]
print("excluded rows", len(exc), "bytes", sum(int(r["bytes_utf8"]) for r in exc))
print("by action bytes", {a: sum(int(r["bytes_utf8"]) for r in rows if r["action"]==a) for a in c})
ret = [r for r in rows if r["action"] == "RETAIN"]
print("retained rows", len(ret), "bytes", sum(int(r["bytes_utf8"]) for r in ret))
print("total manifest bytes", sum(int(r["bytes_utf8"]) for r in rows))

import json
p = r"D:\mink_research\mission_c_final_closeout_20261206\audit\licensing_evidence_matrix.json"
d = json.load(open(p, encoding="utf-8"))
print(type(d), list(d.keys())[:10] if isinstance(d, dict) else len(d))
if isinstance(d, dict):
    for k in list(d.keys())[:3]:
        print("KEY", k, type(d[k]))
        print(json.dumps(d[k], indent=1)[:1200])
elif isinstance(d, list):
    print(json.dumps(d[0], indent=1)[:1500])

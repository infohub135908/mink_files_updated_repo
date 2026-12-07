import json
p = r"D:\mink_mission_staging\audit\content_quality_audit.json"
d = json.load(open(p, encoding="utf-8"))
print("totals", d["totals"])
ds = d["datasets"]
print("datasets type", type(ds), len(ds))
if isinstance(ds, dict):
    k = list(ds)[0]
    print("KEY", k)
    print(json.dumps(ds[k], indent=1)[:900])
else:
    print(json.dumps(ds[0], indent=1)[:900])

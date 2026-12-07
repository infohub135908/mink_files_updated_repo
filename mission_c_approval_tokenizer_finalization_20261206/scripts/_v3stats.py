import json
s = json.load(open(r"D:\mink_research\mission_c_final_closeout_20261206\audit\privacy_benchmark_scan3_state.json", encoding="utf-8"))
for k, v in sorted(s["completed"].items(), key=lambda kv: -kv[1]["records"])[:12]:
    print(f"{k:16s} rec={v['records']:>8d} sec={v['seconds']:>7.1f} samp={v['sampled_records']:>7d}")
print("total records", sum(v["records"] for v in s["completed"].values()))
print("total sec", round(sum(v["seconds"] for v in s["completed"].values()), 1))

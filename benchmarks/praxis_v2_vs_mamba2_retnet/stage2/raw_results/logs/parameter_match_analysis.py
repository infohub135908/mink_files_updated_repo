import json
import os

base = r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2"

for track in ["track_a", "track_b"]:
    cfg_path = os.path.join(base, track, "configurations.json")
    rep_path = os.path.join(base, track, "parameter_report.json")
    with open(cfg_path) as f:
        configs = json.load(f)
    with open(rep_path) as f:
        report = json.load(f)

    # Recompute pairwise deviation per tier from configurations.json
    for tier_name, tier_cfg in configs.items():
        # find matching entry in report
        report_entry = None
        for e in report["tiers"]:
            if e.get("tier_name") == tier_name or True:
                pass
        # match by target
        targets = {arch: v.get("target") for arch, v in tier_cfg.items() if isinstance(v, dict) and "target" in v}
        target_val = None
        for v in targets.values():
            target_val = v
            break
        # find report tier with same target
        rep_entry = None
        for e in report["tiers"]:
            if e.get("target") == target_val:
                rep_entry = e
                break
        if rep_entry is None:
            continue

        # Collect actual params for available architectures
        params = {}
        for arch_name, v in tier_cfg.items():
            if isinstance(v, dict) and v.get("available") is not False and "actual_parameters" in v:
                params[arch_name] = v["actual_parameters"]

        if len(params) >= 2:
            values = list(params.values())
            mean_val = sum(values) / len(values)
            max_dev = max(abs(p - mean_val) / mean_val for p in values)
            min_p = min(values)
            max_p = max(values)
            spread = (max_p - min_p) / min_p if min_p > 0 else float("inf")
            rep_entry["pairwise"] = {
                "architectures": params,
                "mean_parameters": mean_val,
                "max_rel_dev_from_mean": max_dev,
                "max_min_spread": spread,
                "match_within_3pct": max_dev <= 0.03,
                "match_within_1pct": max_dev <= 0.01,
            }
        else:
            rep_entry["pairwise"] = {
                "architectures": params,
                "match_within_3pct": False,
                "match_within_1pct": False,
                "note": "insufficient architectures available",
            }

    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print("Updated %s" % rep_path)

# Print summary
print("\n=== PARAMETER MATCHING SUMMARY ===")
for track in ["track_a", "track_b"]:
    rep_path = os.path.join(base, track, "parameter_report.json")
    with open(rep_path) as f:
        report = json.load(f)
    print("\n--- %s ---" % track)
    print("note:", report.get("note"))
    for e in report["tiers"]:
        pw = e.get("pairwise", {})
        print("  tier target=%s: mean=%s max_dev=%.4f%% within3=%s within1=%s archs=%s" % (
            e.get("target"),
            pw.get("mean_parameters"),
            pw.get("max_rel_dev_from_mean", 0) * 100,
            pw.get("match_within_3pct"),
            pw.get("match_within_1pct"),
            list(pw.get("architectures", {}).keys()),
        ))

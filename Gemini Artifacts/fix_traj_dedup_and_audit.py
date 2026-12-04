import glob
import hashlib
import json
import os
import re
import sqlite3
import urllib.request
import urllib.parse
from collections import Counter

SCRATCH = r"C:\Users\user\.gemini\antigravity\brain\af4b1b0e-517e-4463-b7a3-637d2f09b2dc\scratch"
SAMPLES_DIR = os.path.join(SCRATCH, "samples")
DB_PATH = os.path.join(SCRATCH, "dedup_fingerprints.sqlite")
OUT_JSON = os.path.join(SCRATCH, "phase4_fixed_dedup_and_audit.json")


def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "MINK-Research-Director/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:
        return str(e), None


def fetch_text(url, timeout=20, max_bytes=65536):
    req = urllib.request.Request(url, headers={"User-Agent": "MINK-Research-Director/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(max_bytes)
            return resp.status, data.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:
        return str(e), str(e)


def normalize_text(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def extract_msg_list(obj):
    if isinstance(obj, str):
        s = obj.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, (list, dict)):
                    return extract_msg_list(parsed)
            except Exception:
                pass
        return [obj] if obj.strip() else []
    elif isinstance(obj, list):
        parts = []
        for item in obj:
            if isinstance(item, dict):
                role = str(item.get("role", item.get("from", ""))).lower()
                if role in ("system", "developer"):
                    continue
                for k in ("content", "value", "text", "thought", "observation", "action"):
                    v = item.get(k)
                    if isinstance(v, str) and v.strip():
                        parts.append(f"{role}:{v.strip()}")
                    elif isinstance(v, list):
                        parts.extend(extract_msg_list(v))
                if "tool_calls" in item and item["tool_calls"]:
                    parts.append("tool_calls:" + json.dumps(item["tool_calls"], ensure_ascii=False))
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return parts
    elif isinstance(obj, dict):
        return extract_msg_list([obj])
    return []


def extract_non_system_body(row):
    if not isinstance(row, dict):
        return str(row)
    parts = []
    traj_keys = ("messages", "trajectory", "conversations", "conversation", "history", "steps")
    used_traj = False
    for k in traj_keys:
        if k in row and row[k]:
            extracted = extract_msg_list(row[k])
            if extracted:
                parts.extend(extracted)
                used_traj = True
    if used_traj:
        for meta_k in ("instance_id", "problem_statement", "prompt", "instruction", "question", "query", "text", "code", "output", "response"):
            if meta_k in row and isinstance(row[meta_k], str) and row[meta_k].strip():
                parts.append(row[meta_k].strip())
        return "\n".join(parts)

    # Fallback: skip 'tools', 'system', 'system_prompt'
    filtered = {}
    for k, v in row.items():
        if str(k).lower() in ("system", "system_prompt", "tools", "tool_definitions"):
            continue
        filtered[k] = v
    # Check primary text fields first
    for k in ("text", "content", "code", "body", "source", "prompt", "instruction", "question", "input", "output", "response", "patch"):
        if k in filtered and isinstance(filtered[k], str) and filtered[k].strip():
            parts.append(filtered[k].strip())
    if parts:
        return "\n".join(parts)
    return json.dumps(filtered, sort_keys=True, ensure_ascii=False)


def five_grams(words):
    if len(words) < 5:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def analyze_samples():
    conn = sqlite3.connect(DB_PATH) if os.path.exists(DB_PATH) else None
    local_hashes = {}
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("SELECT sha256, source FROM items")
            for h, src in cur.fetchall():
                local_hashes[h] = src
        except Exception:
            pass

    sample_files = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.jsonl")))
    results = {}
    repo_hashes = {}
    for path in sample_files:
        name = os.path.basename(path).replace(".jsonl", "")
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        exact_set = set()
        exact_dups = 0
        seen_shingles = []
        near_dups = 0
        local_overlaps = 0
        row_hashes = set()
        for r in rows:
            # unwrap HF first-rows wrapper if present
            row_obj = r.get("row", r) if isinstance(r, dict) and "row" in r and isinstance(r["row"], dict) else r
            body = extract_non_system_body(row_obj)
            norm = normalize_text(body)
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            if h in local_hashes:
                local_overlaps += 1
            if h in exact_set:
                exact_dups += 1
            else:
                exact_set.add(h)
            row_hashes.add(h)

            words = norm.split()
            grams = five_grams(words[:250])  # first 250 tokens for fast bounded Jaccard check
            is_near = False
            if grams:
                for prev_grams in seen_shingles:
                    inter = len(grams & prev_grams)
                    if inter:
                        jacc = inter / len(grams | prev_grams)
                        if jacc >= 0.8:
                            is_near = True
                            break
            if is_near:
                near_dups += 1
            seen_shingles.append(grams)

        n = len(rows)
        results[name] = {
            "sample_rows": n,
            "unique_exact": len(exact_set),
            "exact_dup_rate": round(exact_dups / n, 4) if n else 0.0,
            "near_dup_rate_ge_0_8": round(near_dups / n, 4) if n else 0.0,
            "local_corpus_overlap": local_overlaps,
        }
        repo_hashes[name] = row_hashes

    # Check pairwise cross-sample overlaps
    names = list(repo_hashes.keys())
    cross_overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = len(repo_hashes[names[i]] & repo_hashes[names[j]])
            if inter > 0:
                cross_overlaps[f"{names[i]}__{names[j]}"] = inter

    if conn:
        conn.close()
    return results, cross_overlaps


def audit_targeted_items():
    audit = {}

    # 1. Check CoderForge-Preview configs & license field in sample
    cf_sample = os.path.join(SAMPLES_DIR, "togethercomputer__CoderForge-Preview.jsonl")
    if os.path.exists(cf_sample):
        lics = Counter()
        srcs = Counter()
        rewards = Counter()
        with open(cf_sample, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                row_obj = r.get("row", r) if isinstance(r, dict) and "row" in r else r
                lics[str(row_obj.get("license", "MISSING"))] += 1
                srcs[str(row_obj.get("data_source", row_obj.get("source", "MISSING")))] += 1
                rewards[str(row_obj.get("reward", "MISSING"))] += 1
        audit["CoderForge_sample_breakdown"] = {
            "licenses": dict(lics),
            "sources": dict(srcs),
            "rewards": dict(rewards),
        }

    # Fetch CoderForge-Preview configs / splits / first-rows across configs
    for cfg in ("trajectories", "filtered_reward1"):
        st, data = fetch_json(f"https://datasets-server.huggingface.co/first-rows?dataset=togethercomputer/CoderForge-Preview&config={cfg}&split=train")
        if st == 200 and data:
            lics = Counter()
            srcs = Counter()
            for item in data.get("rows", []):
                row_obj = item.get("row", {})
                lics[str(row_obj.get("license", "MISSING"))] += 1
                srcs[str(row_obj.get("data_source", row_obj.get("source", "MISSING")))] += 1
            audit[f"CoderForge_{cfg}_first100"] = {"n": len(data.get("rows", [])), "licenses": dict(lics), "sources": dict(srcs)}
        else:
            audit[f"CoderForge_{cfg}_first100"] = {"status": st}

    # 2. Check ewedubs/linux-kernel-commits-aireason-instruct
    st, api_info = fetch_json("https://huggingface.co/api/datasets/ewedubs/linux-kernel-commits-aireason-instruct")
    st_rm, readme = fetch_text("https://huggingface.co/datasets/ewedubs/linux-kernel-commits-aireason-instruct/raw/main/README.md")
    st_fr, fr_data = fetch_json("https://datasets-server.huggingface.co/first-rows?dataset=ewedubs/linux-kernel-commits-aireason-instruct&config=default&split=train")
    audit["ewedubs_linux_kernel"] = {
        "api_status": st,
        "gated": api_info.get("gated") if api_info else None,
        "card_license": (api_info.get("cardData") or {}).get("license") if api_info else None,
        "readme_snippet": readme[:1200] if st_rm == 200 else str(st_rm),
        "first_row_keys": list(fr_data["rows"][0]["row"].keys()) if (st_fr == 200 and fr_data and fr_data.get("rows")) else None,
        "sample_row0": {k: str(v)[:180] for k, v in fr_data["rows"][0]["row"].items()} if (st_fr == 200 and fr_data and fr_data.get("rows")) else None,
    }

    # 3. Check GenSLM README & PubChem FTP README
    _, genslm_rm = fetch_text("https://raw.githubusercontent.com/ramanathanlab/genslm/main/README.md")
    _, genslm_lic = fetch_text("https://raw.githubusercontent.com/ramanathanlab/genslm/main/LICENSE")
    _, pubchem_rm = fetch_text("https://ftp.ncbi.nlm.nih.gov/pubchem/README")
    audit["genslm"] = {"readme_snippet": genslm_rm[:1200], "license_snippet": genslm_lic[:800]}
    audit["pubchem_ftp"] = {"readme_snippet": pubchem_rm[:1500]}

    # 4. Check R2E-Gym/R2EGym-SFT-Trajectories & SWE-bench/SWE-smith-py (or other splits)
    for ds_id in (
        "R2E-Gym/R2EGym-SFT-Trajectories",
        "R2E-Gym/R2E-Gym-Subset",
        "SWE-bench/SWE-smith",
        "SWE-bench/SWE-smith-trajectories",
        "SWE-bench/SWE-smith-py",
        "SWE-bench/SWE-smith-go",
        "SWE-bench/SWE-smith-cpp",
        "SWE-bench/SWE-smith-rs",
        "SWE-bench/SWE-smith-java",
        "SWE-bench/SWE-smith-js",
        "SWE-bench/SWE-smith-ts",
        "SWE-bench-Live/MultiLang",
    ):
        st, info = fetch_json(f"https://huggingface.co/api/datasets/{ds_id}")
        st_sz, sz = fetch_json(f"https://datasets-server.huggingface.co/size?dataset={ds_id}")
        audit[f"hf_{ds_id}"] = {
            "api_status": st,
            "gated": info.get("gated") if info else None,
            "card_license": (info.get("cardData") or {}).get("license") if info else None,
            "tags": info.get("tags") if info else None,
            "size_info": sz.get("size", {}).get("dataset") if (st_sz == 200 and sz) else st_sz,
        }

    return audit


if __name__ == "__main__":
    sample_stats, cross = analyze_samples()
    audit = audit_targeted_items()
    out = {"sample_dedup": sample_stats, "cross_sample_overlaps": cross, "targeted_audit": audit}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("=== SAMPLE DEDUP (PARSED MESSAGES) ===")
    for k, v in sorted(sample_stats.items()):
        print(f"{k}: n={v['sample_rows']}, uniq={v['unique_exact']}, exact_dup={v['exact_dup_rate']}, near_dup={v['near_dup_rate_ge_0_8']}, local_ov={v['local_corpus_overlap']}")
    print("\n=== CROSS SAMPLE OVERLAPS ===")
    print(json.dumps(cross, indent=2))
    print("\n=== TARGETED AUDIT SUMMARY ===")
    for k, v in audit.items():
        print(f"[{k}] -> {json.dumps(v, ensure_ascii=False)[:350]}")

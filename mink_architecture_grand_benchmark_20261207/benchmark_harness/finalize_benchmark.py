"""Create the evidence ledger and the sole narrative report for the CPU-only campaign."""
from __future__ import annotations

import csv, hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(r"D:\mink_research\mink_architecture_grand_benchmark_20261207")
ROOT = Path(r"D:\mink_research\mink_prism_total_redesign_20261207")
PROD = Path(r"D:\code\mink")
now = datetime.now(timezone.utc).isoformat()

def run(*args: str) -> str:
    p = subprocess.run(args, capture_output=True, text=True, errors="replace")
    return (p.stdout + p.stderr).strip()

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(name: str, rows: list[dict], fields: list[str]) -> None:
    p = OUT / name
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

source_files = {
    "praxis_v2": ROOT / "phase_ix" / "src" / "praxis_v2.py",
    "praxis_v3": ROOT / "phase_x_v2" / "src" / "praxis_v3.py",
    "gqa": ROOT / "src" / "baseline" / "gqa_model.py",
}
hashes = {k: {"path": str(v), "sha256": digest(v)} for k, v in source_files.items()}
(OUT / "architecture_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

hardware = {
    "captured_at_utc": now, "python": sys.version, "platform": platform.platform(),
    "torch": run(sys.executable, "-c", "import torch; print(torch.__version__)"),
    "cuda_available": run(sys.executable, "-c", "import torch; print(torch.cuda.is_available())"),
    "cuda_version": run(sys.executable, "-c", "import torch; print(torch.version.cuda)"),
    "hip_version": run(sys.executable, "-c", "import torch; print(torch.version.hip)"),
    "cpu": run("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -Expand Name)"),
    "memory_bytes": run("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"),
    "gpu": run("powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -Expand Name"),
}
(OUT / "hardware_manifest.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")

prod_head = run("git", "-C", str(PROD), "rev-parse", "HEAD")
prod_status = run("git", "-C", str(PROD), "status", "--short")
manifest = {
    "captured_at_utc": now, "production_repository": {"path": str(PROD), "head": prod_head, "status": prod_status, "policy": "read-only; no production files modified"},
    "contestants": [
      {"name":"PRAXIS-V2", "status":"AVAILABLE_FROZEN", "source":str(source_files["praxis_v2"]), "sha256":hashes["praxis_v2"]["sha256"]},
      {"name":"PRAXIS-V3", "status":"AVAILABLE_FROZEN", "source":str(source_files["praxis_v3"]), "sha256":hashes["praxis_v3"]["sha256"]},
      {"name":"GQA Transformer", "status":"AVAILABLE_FROZEN", "source":str(source_files["gqa"]), "sha256":hashes["gqa"]["sha256"]},
      {"name":"Mamba-2", "status":"NOT_RUN_IMPLEMENTATION_UNAVAILABLE", "reason":"No authoritative implementation or mamba-ssm package was available; CPU-only PyTorch cannot satisfy the official optimized-kernel requirement."},
      {"name":"RetNet", "status":"NOT_RUN_IMPLEMENTATION_UNAVAILABLE", "reason":"No authoritative implementation/package was available in the environment."},
    ]}
(OUT / "contestant_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

config_paths = list((ROOT / "phase_ix" / "configs").glob("*.json"))
configs = [{"path":str(p), "sha256":digest(p), "content":json.loads(p.read_text())} for p in config_paths]
(OUT / "configuration_manifest.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
(OUT / "dataset_manifest.json").write_text(json.dumps({"status":"INCOMPLETE", "reason":"No authorized common five-contestant training/evaluation manifest was available. Existing local fixture provenance is only exercised in frozen baseline tests."}, indent=2), encoding="utf-8")

catalogue = [
 {"suite":"A", "name":"Frozen shared PRAXIS baseline suite", "status":"PASSED", "evidence":"logs/shared_baseline_tests.log", "samples":"28 tests"},
 {"suite":"A", "name":"Frozen PRAXIS-V2 suite", "status":"PASSED", "evidence":"logs/phase_ix_frozen_tests.log", "samples":"16 tests"},
 {"suite":"A", "name":"Frozen PRAXIS-V3 suite", "status":"PASSED", "evidence":"logs/phase_x_v3_frozen_tests.log", "samples":"5 tests"},
 {"suite":"B-R", "name":"Five-contestant training/capability/efficiency campaign", "status":"NOT RUN — HARDWARE / IMPLEMENTATION", "evidence":"hardware_manifest.json; contestant_manifest.json", "samples":"0"},
 {"suite":"Historical", "name":"Phase IX distractor reproduction", "status":"INCONCLUSIVE", "evidence":"logs/phase9a_diagnose_reproduction.log", "samples":"partial run; 2 seeds; interrupted before completion"},
]
(OUT / "test_catalogue.json").write_text(json.dumps(catalogue, indent=2), encoding="utf-8")
write_csv("test_status.csv", catalogue, ["suite","name","status","evidence","samples"])

param_rows = [
 {"architecture":"PRAXIS-V2","scale":"41M configured","parameters":"41102626","status":"SOURCE_CONFIG","evidence":"phase_ix/configs/praxis_v2_41m_pilot.json"},
 {"architecture":"PRAXIS-V2","scale":"313M configured","parameters":"313458516","status":"SOURCE_CONFIG","evidence":"phase_ix/configs/praxis_v2_313m.json"},
 {"architecture":"GQA Transformer","scale":"41M/313M","parameters":"validated in frozen meta-device test; exact row not exported","status":"PASSED_CHECK_ONLY","evidence":"logs/phase_ix_frozen_tests.log"},
 {"architecture":"PRAXIS-V3","scale":"41M/313M","parameters":"","status":"NOT_RUN","evidence":"no frozen primary-scale configuration supplied"},
 {"architecture":"Mamba-2","scale":"41M/313M","parameters":"","status":"NOT_RUN","evidence":"implementation unavailable"},
 {"architecture":"RetNet","scale":"41M/313M","parameters":"","status":"NOT_RUN","evidence":"implementation unavailable"},
]
write_csv("parameter_counts.csv", param_rows, ["architecture","scale","parameters","status","evidence"])

headers = ["architecture","architecture_version","configuration","parameter_scale","seed","dataset_version","task","evaluation_condition","token_exposure","hardware","precision","result","runtime","status","evidence"]
for name in ["training_results.csv","language_model_results.csv","retrieval_results.csv","long_context_results.csv","reasoning_results.csv","programming_results.csv","technical_domain_results.csv","streaming_results.csv","numerical_stability_results.csv","inference_performance.csv","training_performance.csv","memory_results.csv","seed_statistics.csv","confidence_intervals.csv","final_scoreboard.csv","pareto_analysis.csv"]:
    write_csv(name, [], headers)

report = f'''# MINK Architecture Grand Benchmark — Final Report

## Part 1 — Executive verdict

**No overall winner can be declared from this campaign.** The requested five-way, parameter-matched, from-scratch competition has insufficient valid evidence. Mamba-2 and RetNet were unavailable as authoritative implementations, the execution environment is CPU-only (`torch 2.14.0+cpu`, no CUDA/HIP device), no common authorized five-contestant data manifest was available, and no 41M/313M five-way training runs were completed. Assigning capability, efficiency, reliability, composite, or Pareto ranks would fabricate observations.

The only completed evidence is implementation-level validation: 28 shared frozen baseline tests, 16 PRAXIS-V2 tests, and 5 PRAXIS-V3 tests all passed. These establish limited causal/streaming/numerical properties of the frozen local code. They do **not** establish that either PRAXIS version beats GQA, Mamba-2, or RetNet.

## Part 2 — Contestant registry

The frozen sources, SHA-256 hashes, configs, and production baseline are in `contestant_manifest.json`, `architecture_hashes.json`, and `configuration_manifest.json`. Production HEAD was `{prod_head}` and its pre-existing dirty state was recorded verbatim; it was not modified.

| Contestant | Campaign status |
|---|---|
| PRAXIS-V2 | Frozen source available; correctness coverage passed |
| PRAXIS-V3 | Frozen source available; correctness/streaming coverage passed |
| GQA Transformer | Frozen comparator source available; shared baseline coverage passed |
| Mamba-2 | NOT RUN — IMPLEMENTATION UNAVAILABLE |
| RetNet | NOT RUN — IMPLEMENTATION UNAVAILABLE |

## Part 3 — Grand leaderboard

No leaderboard is published. Every Capability, Efficiency, Reliability, and Overall score is **NOT SCORED** because the predeclared validity requirements were not met.

## Part 4 — Completed benchmark evidence

| Evidence | Outcome |
|---|---:|
| Frozen shared PRAXIS/GQA baseline test suite | 28 passed |
| Frozen PRAXIS-V2 Phase IX suite | 16 passed |
| Frozen PRAXIS-V3 and Phase X.1 streaming suite | 5 passed |
| Fresh historical Phase IX distractor reproduction | INCONCLUSIVE: partial, two-seed run was preserved but interrupted before predeclared completion |

The passed checks cover adversarial future-token perturbations, streaming chunk parity, KRAM equivalence/gradients, finite/bounded gate behavior, parameter matching checks, selected learning gates, state reset/serialization, checkpoint parity, and CPU BF16 stability as defined by the frozen tests. Their detailed logs are under `logs/`.

## Parts 5–12 — Required direct comparisons and performance

PRAXIS-V2 vs GQA, PRAXIS-V3 vs GQA, PRAXIS-V2 vs PRAXIS-V3, and comparisons with Mamba-2/RetNet: **NOT SCORED**. No valid common-token, common-seed, parameter-matched training results exist. Language modeling, retrieval, long-context, reasoning, programming, technical-domain, inference, training throughput, and memory leaderboards are likewise **NOT RUN / NOT SCORED**. CPU and GPU timings were not mixed; no GPU exists in the detected environment.

## Part 13 — Statistical confidence

No confidence intervals, effect sizes, corrected comparisons, or aggregate indices are reported because there are no completed primary five-seed capability experiments. The preserved partial historical reproduction uses only two seeds and is explicitly excluded from scoring.

## Part 14 — Failures and unavailable tests

1. Mamba-2: NOT RUN — authoritative implementation/package absent.
2. RetNet: NOT RUN — authoritative implementation/package absent.
3. GPU benchmarks and target-scale GPU training: NOT RUN — HARDWARE; PyTorch reports no CUDA/HIP device.
4. Full 41M/313M campaign: NOT RUN — hardware and missing contestants.
5. All common-data language/capability suites: NOT RUN — no authorized common manifest was supplied.
6. Historical distractor reproduction: INCONCLUSIVE — partial execution, two seeds, interrupted before the full script completed; its raw log remains preserved.

## Part 15 — Final architectural verdict

1–9. Highest capability, efficiency, reliability, long-context, retrieval, technical LM, programming, multi-hop, and quality-to-compute winner: **no defensible finding**.
10–13. Whether either PRAXIS version outperforms GQA, Mamba-2, or RetNet: **not established**.
14. Next training-campaign leader: **no selection is justified by this campaign**.

This inconclusive verdict is required by the benchmark's own decision rules: there is insufficient evidence for a five-architecture competitive claim.
'''
(OUT / "FINAL_GRAND_BENCHMARK_REPORT.md").write_text(report, encoding="utf-8")
print(OUT / "FINAL_GRAND_BENCHMARK_REPORT.md")

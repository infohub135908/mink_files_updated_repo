"""Master Stage 1 correctness test runner.

Runs every test module under correctness/ and consolidates results into
raw_results/correctness/summary.json plus a human-readable report.

Usage:
  python run_all_tests.py

Each test module must expose `run_all(out_dir) -> summary_path` and append
JSONL results to raw_results/correctness/<test_name>.jsonl.
"""

from __future__ import annotations

import importlib
import json
import os
import sys

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")

TEST_MODULES = [
    "correctness.test_praxis",
    "correctness.test_mamba2",
    "correctness.test_retnet",
    "correctness.test_causality",
    "correctness.test_gradients",
    "correctness.test_equivalence",
    "correctness.test_state",
]


def main() -> None:
    base = r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet"
    out_dir = os.path.join(base, "raw_results", "correctness")
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for modname in TEST_MODULES:
        print("=" * 70)
        print("RUNNING %s" % modname)
        print("=" * 70)
        mod = importlib.import_module(modname)
        try:
            mod.run_all(out_dir)
        except Exception as exc:  # noqa: BLE001
            print("MODULE %s FAILED TO RUN: %r" % (modname, exc))

    # Collect every JSONL result file written by the test modules (named per
    # test, e.g. praxis_basic_forward.jsonl), not per module.
    from collections import defaultdict
    per_test = defaultdict(list)
    if os.path.isdir(out_dir):
        for fname in sorted(os.listdir(out_dir)):
            if not fname.endswith(".jsonl"):
                continue
            jp = os.path.join(out_dir, fname)
            with open(jp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        per_test[r["test_name"]].append(r)
                        all_results.append(r)

    # Console report
    for tname in sorted(per_test):
        recs = per_test[tname]
        print("  %s: %d results" % (tname, len(recs)))
        for r in recs:
            print("    - %s: %s  %s" % (r["test_name"], r["result"], r["message"][:90]))

    # Consolidated summary
    passed = sum(1 for r in all_results if r["result"] == "PASS")
    failed = sum(1 for r in all_results if r["result"] == "FAIL")
    blocked = sum(1 for r in all_results if r["result"] == "BLOCKED")
    unsupported = sum(1 for r in all_results if r["result"] == "UNSUPPORTED")
    summary = {
        "generated_at_utc": _now_utc(),
        "platform": _platform(),
        "torch_threads": _threads(),
        "ram_bytes": _ram_bytes(),
        "total_tests": len(all_results),
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "unsupported": unsupported,
        "per_test": {k: len(v) for k, v in per_test.items()},
        "per_test_passed": {
            k: sum(1 for r in v if r["result"] == "PASS") for k, v in per_test.items()
        },
        "per_test_failed": {
            k: sum(1 for r in v if r["result"] == "FAIL") for k, v in per_test.items()
        },
        "per_test_blocked": {
            k: sum(1 for r in v if r["result"] == "BLOCKED") for k, v in per_test.items()
        },
        "results": all_results,
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=" * 70)
    print("STAGE 1 CORRECTNESS SUMMARY")
    print("=" * 70)
    print("Total tests : %d" % len(all_results))
    print("PASS        : %d" % passed)
    print("FAIL        : %d" % failed)
    print("BLOCKED     : %d" % blocked)
    print("UNSUPPORTED : %d" % unsupported)
    print("Summary JSON: %s" % summary_path)
    return summary


def _now_utc():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _platform():
    import platform
    return platform.platform()


def _threads():
    import torch
    return torch.get_num_threads()


def _ram_bytes():
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullExtendedVirtual", ctypes.c_ulonglong),
            ]
        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullTotalPhys)
    except Exception:
        pass
    return None


if __name__ == "__main__":
    main()

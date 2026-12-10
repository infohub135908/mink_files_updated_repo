"""Shared result recorder for Stage 1 correctness tests.

Every test result records (Section 11):
  - architecture, version, source hash/commit
  - configuration, input shape, sequence length
  - numerical precision, CPU thread count
  - test script name, result (PASS/FAIL/BLOCKED), error measurements
Results are appended as JSONL to raw_results/correctness/<test_name>.jsonl
and a consolidated summary is written to raw_results/correctness/summary.json.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch

# Source version identifiers (mirrors adapters/common_interface.py)
PRAXIS_SOURCE = "D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"


@dataclass
class TestResult:
    test_name: str
    architecture: str
    architecture_version: str
    source: str
    source_commit: Optional[str]
    configuration: dict
    input_shape: list
    sequence_length: int
    precision: str
    cpu_threads: int
    test_script: str
    result: str  # PASS / FAIL / BLOCKED
    message: str
    measurements: dict = field(default_factory=dict)
    duration_seconds: float = 0.0
    timestamp_utc: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp_utc"] = self.timestamp_utc or _now_utc()
        return d


def _now_utc() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class ResultRecorder:
    def __init__(self, out_dir: str, test_script: str) -> None:
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.test_script = test_script
        self.results: list[dict] = []

    def record(self, result: TestResult) -> None:
        result.timestamp_utc = result.timestamp_utc or _now_utc()
        d = result.to_dict()
        self.results.append(d)
        # Append JSONL per test
        path = os.path.join(self.out_dir, f"{result.test_name}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, default=str) + "\n")

    def save_summary(self) -> str:
        path = os.path.join(self.out_dir, "summary.json")
        summary = {
            "generated_at_utc": _now_utc(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "ram_bytes": _ram_bytes(),
            "torch_threads": torch.get_num_threads(),
            "total_tests": len(self.results),
            "passed": sum(1 for r in self.results if r["result"] == "PASS"),
            "failed": sum(1 for r in self.results if r["result"] == "FAIL"),
            "blocked": sum(1 for r in self.results if r["result"] == "BLOCKED"),
            "results": self.results,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        return path


def _ram_bytes() -> Optional[int]:
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        c_kernel32 = ctypes.windll.kernel32
        mem = ctypes.c_ulonglong(0)
        # GlobalMemoryStatusEx
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullExtendedVirtual", ctypes.c_ulonglong),
            ]
        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullTotalPhys)
    except Exception:
        pass
    return None


def check_finite(t: Tensor, name: str) -> tuple[bool, float, float]:
    """Return (is_finite, max_abs, mean_abs)."""
    if not torch.isfinite(t).all():
        return False, float("nan"), float("nan")
    return True, float(t.abs().max().item()), float(t.abs().mean().item())


def grads_ok(model) -> tuple[bool, int, int, float, list[str]]:
    """Inspect gradients: (all_finite, n_total, n_missing, max_grad, zero_grad_names)."""
    total = 0
    missing = []
    zero = []
    maxg = 0.0
    all_finite = True
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total += 1
        if p.grad is None:
            missing.append(name)
            all_finite = False
            continue
        if not torch.isfinite(p.grad).all():
            all_finite = False
        g = float(p.grad.abs().max().item())
        maxg = max(maxg, g)
        if g == 0.0:
            zero.append(name)
    return all_finite, total, len(missing), maxg, zero

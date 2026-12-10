"""Stage 1 correctness tests for Mamba-2 CPU reference (Objective 6).

Tests 10.1 (basic forward), 10.2 (backward), and 10.8 (numerical stability)
for the Mamba-2 CPU reference mixer block.

IMPORTANT: This is an ARCHITECTURE-CORE (mixer block) test, not a complete
language model. Mamba2CPUReference has no embedding and no vocab output head;
loss is computed as MSE against a target tensor for backward testing only.

Source under test (CPU reference, traced to official Mamba-2):
  adapters/mamba2_cpu_reference.py
  -> upstream/mamba/mamba_ssm/modules/mamba2_simple.py (architecture)
  -> upstream/mamba/mamba_ssm/modules/ssd_minimal.py (SSD Listing 1)
  upstream commit: e9594ce1c732d97440f0332fdc43170a2294dbfa (Apache-2.0)
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
from correctness.test_runner import (  # noqa: E402
    ResultRecorder, TestResult, check_finite, grads_ok,
    MAMBA2_SOURCE_COMMIT,
)

TINY_CFG = dict(
    d_model=16, d_state=8, d_conv=4, expand=2, headdim=8,
    ngroups=1, chunk_size=4,
)
PRECISION = "float32"
THREADS = torch.get_num_threads()
SOURCE = ("Mamba-2 CPU reference (mathematical port; not optimized GPU); "
          "upstream commit %s" % MAMBA2_SOURCE_COMMIT)


def _make_result(recorder, test_name, configuration, input_shape, seq_len,
                 result, message, measurements, start):
    return TestResult(
        test_name=test_name,
        architecture="Mamba-2",
        architecture_version="CPU reference (mathematical port)",
        source=SOURCE,
        source_commit=MAMBA2_SOURCE_COMMIT,
        configuration=dict(configuration),
        input_shape=list(input_shape),
        sequence_length=seq_len,
        precision=PRECISION,
        cpu_threads=THREADS,
        test_script="correctness/test_mamba2.py",
        result=result,
        message=message,
        measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def test_basic_forward(recorder):
    """10.1 Basic forward correctness (mixer block)."""
    start = time.perf_counter()
    try:
        m = Mamba2CPUReference(**TINY_CFG)
        B, L, D = 2, 8, TINY_CFG["d_model"]
        u = torch.randn(B, L, D)
        out = m(u)
        ok_shape = tuple(out.shape) == (B, L, D)
        finite, max_abs, mean_abs = check_finite(out, "output")
        n_params = sum(p.numel() for p in m.parameters())
        passed = ok_shape and finite and n_params > 0
        recorder.record(_make_result(
            recorder, "mamba2_basic_forward", TINY_CFG, (B, L, D), L,
            "PASS" if passed else "FAIL",
            "forward shape=%s finite=%s params=%d" % (
                tuple(out.shape), finite, n_params),
            dict(output_shape=list(out.shape), max_output_abs=max_abs,
                 mean_output_abs=mean_abs, total_parameters=n_params,
                 output_shape_ok=bool(ok_shape)), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "mamba2_basic_forward", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_backward(recorder):
    """10.2 Backward correctness (mixer block, MSE loss vs target)."""
    start = time.perf_counter()
    try:
        m = Mamba2CPUReference(**TINY_CFG)
        B, L, D = 2, 8, TINY_CFG["d_model"]
        u = torch.randn(B, L, D)
        target = torch.randn(B, L, D)
        m.zero_grad()
        out = m(u)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        all_finite, n_total, n_missing, max_grad, zero_names = grads_ok(m)
        passed = all_finite and n_missing == 0 and n_total > 0
        recorder.record(_make_result(
            recorder, "mamba2_backward", TINY_CFG, (B, L, D), L,
            "PASS" if passed else "FAIL",
            "grads_finite=%s total=%d missing=%d zero=%d max_grad=%.3e" % (
                all_finite, n_total, n_missing, len(zero_names), max_grad),
            dict(all_grads_finite=bool(all_finite), n_params_with_grad=n_total,
                 n_missing_grads=n_missing, n_zero_grads=len(zero_names),
                 max_grad_abs=max_grad, zero_grad_names=zero_names,
                 loss=loss.item()), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "mamba2_backward", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_numerical_stability(recorder):
    """10.8 Numerical stability spot checks (Mamba-2 mixer block)."""
    start = time.perf_counter()
    try:
        m = Mamba2CPUReference(**TINY_CFG)
        B, L, D = 2, 8, TINY_CFG["d_model"]
        cases = {
            "normal": torch.randn(B, L, D),
            "zeros": torch.zeros(B, L, D),
            "constant_one": torch.ones(B, L, D),
            "large": torch.full((B, L, D), 3.0),
            "tiny": torch.full((B, L, D), 1e-4),
        }
        nan_incidents = 0
        worst_out = 0.0
        worst_grad = 0.0
        details = {}
        for name, u in cases.items():
            m.zero_grad()
            out = m(u)
            finite, max_abs, _ = check_finite(out, name)
            if not finite:
                nan_incidents += 1
            worst_out = max(worst_out, max_abs)
            loss = ((out - out.detach()) ** 2).mean()  # zero loss, still exercises backward
            loss.backward()
            all_finite, _, _, max_grad, _ = grads_ok(m)
            if not all_finite:
                nan_incidents += 1
            worst_grad = max(worst_grad, max_grad)
            details[name] = dict(max_output_abs=max_abs, output_finite=bool(finite),
                                 max_grad_abs=max_grad, grads_finite=bool(all_finite))
        passed = nan_incidents == 0
        recorder.record(_make_result(
            recorder, "mamba2_numerical_stability", TINY_CFG, (B, L, D), L,
            "PASS" if passed else "FAIL",
            "stability over %d input cases; nan_incidents=%d worst_out=%.3e worst_grad=%.3e" % (
                len(cases), nan_incidents, worst_out, worst_grad),
            dict(nan_incidents=nan_incidents, worst_output_abs=worst_out,
                 worst_grad_abs=worst_grad, cases=details), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "mamba2_numerical_stability", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_mamba2.py")
    test_basic_forward(recorder)
    test_backward(recorder)
    test_numerical_stability(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_mamba2.py done")

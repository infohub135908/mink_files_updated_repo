"""Stage 1 gradient + isolation tests (Objective 6, sections 10.2/10.4/10.5).

Extended backward checks: per-block gradient existence, finiteness, magnitude,
missing gradients, unexpected zero gradients.
Batch isolation (10.4): changing one batch example must not affect others.
Sequence isolation (10.5): state does not leak between separate requests.

All tests on CPU, tiny config.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402
from correctness.test_runner import ResultRecorder, TestResult, grads_ok  # noqa: E402

PRAXIS_SOURCE = "D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"
PRECISION = "float32"
THREADS = torch.get_num_threads()
TOL = 1e-5


def _result(recorder, test_name, architecture, version, source, source_commit,
            configuration, input_shape, seq_len, result, message, measurements, start):
    return TestResult(
        test_name=test_name, architecture=architecture,
        architecture_version=version, source=source, source_commit=source_commit,
        configuration=dict(configuration), input_shape=list(input_shape),
        sequence_length=seq_len, precision=PRECISION, cpu_threads=THREADS,
        test_script="correctness/test_gradients.py", result=result,
        message=message, measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def test_praxis_gradients_detail(recorder):
    """10.2 Extended backward: per-block gradient existence/finiteness/zero-check."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(
            vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
            ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
            max_context=64, backend="math",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        model = PRAXISV2Adapter(cfg)
        B, T = 2, 5
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        model.zero_grad()
        loss = model.compute_loss(tok)
        loss.backward()
        all_finite, n_total, n_missing, max_grad, zero_names = grads_ok(model.model)
        # Block-level: check embedding and a couple of block params have grads
        block_grads = {}
        for name, p in model.model.named_parameters():
            top = name.split(".")[0]
            if p.grad is not None:
                block_grads.setdefault(top, []).append(float(p.grad.abs().max().item()))
        passed = all_finite and n_missing == 0 and n_total > 0
        cfg_dict = {k: (list(v) if k == "schedule" else v) for k, v in vars(cfg).items()}
        recorder.record(_result(
            recorder, "praxis_gradients_detail", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, cfg_dict, (B, T, cfg.vocab_size), T,
            "PASS" if passed else "FAIL",
            "grads_finite=%s total=%d missing=%d zero=%d max_grad=%.3e; blocks_with_grad=%s" % (
                all_finite, n_total, n_missing, len(zero_names), max_grad,
                sorted(block_grads.keys())),
            dict(all_grads_finite=bool(all_finite), n_params_with_grad=n_total,
                 n_missing_grads=n_missing, n_zero_grads=len(zero_names),
                 max_grad_abs=max_grad, zero_grad_names=zero_names,
                 block_max_grad=block_grads, loss=loss.item()), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "praxis_gradients_detail", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, dict(vocab_size=16, d_model=8, layers=4),
            (2, 5, 16), 5, "FAIL", "exception: %r" % (e,), {}, start))


def test_batch_isolation(recorder):
    """10.4 Batch isolation: changing example b=1 must not change output for b=0."""
    start = time.perf_counter()
    try:
        # PRAXIS v2
        cfg = PRAXISV2Config(
            vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
            ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
            max_context=64, backend="math",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        pmodel = PRAXISV2Adapter(cfg)
        B, T = 2, 5
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        out_a = pmodel.forward(tok).detach()
        tok_b = tok.clone()
        tok_b[1, :] = torch.randint(0, cfg.vocab_size, (T,))  # change only example 1
        out_b = pmodel.forward(tok_b).detach()
        diff_p = (out_a[0] - out_b[0]).abs().max().item()

        # Mamba-2 mixer core
        mmodel = Mamba2CPUReference(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4)
        u = torch.randn(B, T, 16)
        out_a_m = mmodel.forward(u).detach()
        u_b = u.clone()
        u_b[1] = torch.randn(T, 16) * 3.0
        out_b_m = mmodel.forward(u_b).detach()
        diff_m = (out_a_m[0] - out_b_m[0]).abs().max().item()

        # RetNet retention core (parallel)
        rmodel = RetNetAdapter(embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4)
        x = torch.randn(B, T, 16)
        out_a_r = rmodel.forward_parallel(x).detach()
        x_b = x.clone()
        x_b[1] = torch.randn(T, 16) * 3.0
        out_b_r = rmodel.forward_parallel(x_b).detach()
        diff_r = (out_a_r[0] - out_b_r[0]).abs().max().item()

        passed = diff_p < TOL and diff_m < TOL and diff_r < TOL
        recorder.record(_result(
            recorder, "batch_isolation", "PRAXIS v2 / Mamba-2 / RetNet",
            "multi", "see per-architecture sources", None,
            dict(praxis_d_model=8, mamba_d_model=16, retnet_embed_dim=16),
            (2, 5, 16), 5, "PASS" if passed else "FAIL",
            "unaffected-example max diff: PRAXIS=%.3e Mamba2=%.3e RetNet=%.3e tol=%.1e" % (
                diff_p, diff_m, diff_r, TOL),
            dict(praxis_diff=diff_p, mamba2_diff=diff_m, retnet_diff=diff_r,
                 tolerance=TOL, all_isolated=bool(passed)), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "batch_isolation", "multi", "multi", "multi", None,
            dict(), (2, 5, 16), 5, "FAIL", "exception: %r" % (e,), {}, start))


def test_sequence_isolation(recorder):
    """10.5 Sequence isolation: independent forward calls reproduce; no state leak."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(
            vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
            ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
            max_context=64, backend="math",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        model = PRAXISV2Adapter(cfg)
        tok_a = torch.randint(0, cfg.vocab_size, (1, 5))
        tok_b = torch.randint(0, cfg.vocab_size, (1, 7))
        # Run A then B then A again; A's result must be identical both times
        out_a1, _ = model.forward_with_state(tok_a, state=None)
        out_b, _ = model.forward_with_state(tok_b, state=None)
        out_a2, _ = model.forward_with_state(tok_a, state=None)
        diff = (out_a1 - out_a2).abs().max().item()
        passed = diff < TOL
        cfg_dict = {k: (list(v) if k == "schedule" else v) for k, v in vars(cfg).items()}
        recorder.record(_result(
            recorder, "sequence_isolation_praxis", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, cfg_dict, (1, 7, cfg.vocab_size), 7,
            "PASS" if passed else "FAIL",
            "repeated identical request reproducible after intervening request; max_abs=%.3e tol=%.1e" % (
                diff, TOL),
            dict(diff=diff, tolerance=TOL), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "sequence_isolation_praxis", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, dict(vocab_size=16, d_model=8, layers=4),
            (1, 7, 16), 7, "FAIL", "exception: %r" % (e,), {}, start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_gradients.py")
    test_praxis_gradients_detail(recorder)
    test_batch_isolation(recorder)
    test_sequence_isolation(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_gradients.py done")

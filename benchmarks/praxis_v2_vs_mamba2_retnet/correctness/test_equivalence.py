"""Stage 1 equivalent-execution-mode tests (Objective 6, section 10.7).

Compares mathematically equivalent formulations where each architecture
provides them:

  - Mamba-2: SSD parallel scan (ssd_minimal_discrete) vs a step-by-step
    sequential SSD recurrence (validates the CPU port of Listing 1).
  - RetNet: parallel vs recurrent vs chunkwise (parity already established;
    chunkwise equals parallel exactly only at chunk_size == seq length).
  - PRAXIS v2: chunk_kram vs sequential_kram (the KRAM block's two
    implementations are documented as mathematically identical).

All tests on CPU, tiny config.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.mamba2_cpu_reference import (  # noqa: E402
    Mamba2CPUReference, ssd_minimal_discrete,
)
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402

# Make the frozen PRAXIS `src` package importable for kram_ops BEFORE importing it
sys.path.insert(0, r"D:\mink_research\mink_prism_total_redesign_20261207")
from src.operations.kram_ops import (  # noqa: E402
    chunk_kram, sequential_kram,
)
from correctness.test_runner import ResultRecorder, TestResult  # noqa: E402

PRAXIS_SOURCE = "D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"
PRECISION = "float32"
THREADS = torch.get_num_threads()


def _result(recorder, test_name, architecture, version, source, source_commit,
            configuration, input_shape, seq_len, result, message, measurements, start):
    return TestResult(
        test_name=test_name, architecture=architecture,
        architecture_version=version, source=source, source_commit=source_commit,
        configuration=dict(configuration), input_shape=list(input_shape),
        sequence_length=seq_len, precision=PRECISION, cpu_threads=THREADS,
        test_script="correctness/test_equivalence.py", result=result,
        message=message, measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def test_mamba2_ssd_equivalence(recorder):
    """10.7 Mamba-2: SSD parallel scan vs sequential recurrence."""
    start = time.perf_counter()
    try:
        def sequential_ssd(X, A_logdecay, B, C):
            Bsz, L, H, P = X.shape
            N = B.shape[-1]
            S = torch.zeros(Bsz, H, P, N, dtype=X.dtype, device=X.device)
            outs = []
            for t in range(L):
                At = torch.exp(A_logdecay[:, t])
                Xt = X[:, t]
                Bt = B[:, t]
                Ct = C[:, t]
                S = At[:, :, None, None] * S + Xt[:, :, :, None] * Bt[:, :, None, :]
                yt = torch.einsum("bhn,bhpn->bhp", Ct, S)
                outs.append(yt)
            return torch.stack(outs, dim=1)

        results = []
        for (Bsz, L, H, P, N, chunk) in [(1, 8, 2, 4, 4, 4), (2, 12, 3, 4, 6, 4),
                                         (1, 16, 4, 8, 8, 8)]:
            X = torch.randn(Bsz, L, H, P)
            dt = torch.rand(Bsz, L, H)
            A_base = -torch.exp(torch.rand(H))
            A = A_base[None, None, :] * dt
            BB = torch.randn(Bsz, L, H, N)
            C = torch.randn(Bsz, L, H, N)
            Y_par, _ = ssd_minimal_discrete(X, A, BB, C, block_len=chunk)
            Y_seq = sequential_ssd(X, A, BB, C)
            d = (Y_par - Y_seq).abs().max().item()
            r = d / (Y_seq.abs().max().clamp(min=1e-8)).item()
            results.append(dict(B=Bsz, L=L, H=H, P=P, N=N, chunk=chunk,
                                max_abs=d, rel=r, ok=r < 1e-5))
        passed = all(r["ok"] for r in results)
        worst = max(r["rel"] for r in results)
        recorder.record(_result(
            recorder, "mamba2_ssd_equivalence", "Mamba-2",
            "CPU reference (mathematical port)",
            "Mamba-2 CPU reference; upstream commit %s" % MAMBA2_SOURCE_COMMIT,
            MAMBA2_SOURCE_COMMIT,
            dict(d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4),
            (2, 12, 16), 12, "PASS" if passed else "FAIL",
            "SSD parallel vs sequential: %d cases, worst rel=%.3e (tol 1e-5)" % (
                len(results), worst),
            dict(cases=results, worst_rel=worst, all_ok=bool(passed)), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "mamba2_ssd_equivalence", "Mamba-2", "CPU reference",
            "Mamba-2 CPU reference; upstream commit %s" % MAMBA2_SOURCE_COMMIT,
            MAMBA2_SOURCE_COMMIT, dict(), (2, 12, 16), 12, "FAIL",
            "exception: %r" % (e,), {}, start))


def test_praxis_kram_equivalence(recorder):
    """10.7 PRAXIS: chunk_kram vs sequential_kram (documented mathematical identity)."""
    start = time.perf_counter()
    try:
        torch.manual_seed(3)
        B, T, H, dh = 2, 16, 2, 4
        q = torch.randn(B, T, H, dh)
        k = torch.randn(B, T, H, dh)
        v = torch.randn(B, T, H, dh)
        alpha = torch.sigmoid(torch.randn(B, T, H))
        beta = torch.sigmoid(torch.randn(B, T, H))
        chunk_size = 4
        y_chunk, _ = chunk_kram(q, k, v, alpha, beta, chunk_size=chunk_size,
                                initial_state=None, use_delta_rule=True)
        y_seq, _ = sequential_kram(q, k, v, alpha, beta, initial_state=None,
                                   use_delta_rule=True)
        d = (y_chunk - y_seq).abs().max().item()
        r = d / (y_seq.abs().max().clamp(min=1e-8)).item()
        passed = d < 1e-5 and r < 1e-5
        recorder.record(_result(
            recorder, "praxis_kram_equivalence", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None,
            dict(d_model=8, chunk_size=4, use_key_ctx=True, use_delta_rule=True),
            (B, T, H * dh), T, "PASS" if passed else "FAIL",
            "chunk_kram vs sequential_kram: max_abs=%.3e rel=%.3e tol=1e-5" % (d, r),
            dict(max_abs=d, rel=r, chunk_size=chunk_size, seq_len=T,
                 use_delta_rule=True), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "praxis_kram_equivalence", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, dict(), (2, 16, 8), 16, "FAIL",
            "exception: %r" % (e,), {}, start))


def test_retnet_modes(recorder):
    """10.7 RetNet: parallel vs recurrent vs chunkwise (re-confirm parity)."""
    start = time.perf_counter()
    try:
        B, T, D, V, H, chunk = 2, 8, 16, 16, 4, 4
        assert T % chunk == 0
        torch.manual_seed(7)
        x = torch.randn(B, T, D)
        # SAME instance for all three modes so weights are identical
        ret = RetNetAdapter(embed_dim=D, value_dim=V, num_heads=H, recurrent_chunk_size=chunk)
        out_p = ret.forward_parallel(x)
        out_r = ret.forward_recurrent(x)
        out_c = ret.forward_chunkwise(x, chunk_size=chunk)
        d_pr = (out_p - out_r).abs().max().item()
        r_pr = d_pr / (out_r.abs().max().clamp(min=1e-8)).item()
        d_pc = (out_p - out_c).abs().max().item()
        r_pc = d_pc / (out_c.abs().max().clamp(min=1e-8)).item()
        passed = r_pr < 1e-5  # parallel == recurrent is the strict claim
        recorder.record(_result(
            recorder, "retnet_modes", "RetNet", "TorchScale retention core (official component)",
            "RetNet TorchScale retention core; upstream commit %s" % RETNET_SOURCE_COMMIT,
            RETNET_SOURCE_COMMIT,
            dict(embed_dim=D, value_dim=V, num_heads=H, chunk_size=chunk),
            (B, T, D), T, "PASS" if passed else "FAIL",
            "par-vs-rec rel=%.3e (PASS if <1e-5); par-vs-chunk rel=%.3e (chunk=%d,T=%d; exact if chunk==T)" % (
                r_pr, r_pc, chunk, T),
            dict(par_vs_rec_rel=r_pr, par_vs_rec_ok=bool(passed),
                 par_vs_chunk_rel=r_pc, chunk_size=chunk, seq_len=T,
                 note="chunkwise == parallel exactly only when chunk_size == seq_len"), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "retnet_modes", "RetNet", "TorchScale retention core (official component)",
            "RetNet TorchScale retention core; upstream commit %s" % RETNET_SOURCE_COMMIT,
            RETNET_SOURCE_COMMIT, dict(), (2, 8, 16), 8, "FAIL",
            "exception: %r" % (e,), {}, start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_equivalence.py")
    test_mamba2_ssd_equivalence(recorder)
    test_praxis_kram_equivalence(recorder)
    test_retnet_modes(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_equivalence.py done")

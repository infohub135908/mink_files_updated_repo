"""Phase X Generator & Oracle Integrity Tests (`test_benchmarks_and_oracles.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase_x.src.phase_x_benchmarks import (
    QUERY,
    adversarial_distractor_batch,
    de_shortcutted_temporal_override_batch,
    fixed_conditional_batch,
    multihop_graph_batch,
    oracle_solve_kv,
    wilson_interval,
)


def test_adversarial_distractor_independent_distance_and_randomized_pos():
    g = torch.Generator().manual_seed(7)
    b1 = adversarial_distractor_batch(16, records=4, decoy_pairs=32, extra_filler=8, query_distance=16, vocab=128, g=g)
    b2 = adversarial_distractor_batch(16, records=4, decoy_pairs=32, extra_filler=8, query_distance=64, vocab=128, g=g)
    assert b2.tokens.shape[1] - b1.tokens.shape[1] == 48  # exact independent distance delta
    # Verify query keys are NOT stuck at position 0 (target appears throughout shuffled record slots)
    first_keys = set(b1.tokens[:, 0].tolist())
    assert len(first_keys) > 4
    for i in range(16):
        assert oracle_solve_kv(b1.tokens[i].tolist(), hop_depth=1) == int(b1.answers[i])
        assert oracle_solve_kv(b2.tokens[i].tolist(), hop_depth=1) == int(b2.answers[i])


def test_multihop_strict_oracle_and_disjoint_edge_parity_split():
    g = torch.Generator().manual_seed(19)
    tr = multihop_graph_batch(24, hops=2, chains=3, distractors=6, vocab=96, g=g, edge_parity=0)
    ev = multihop_graph_batch(24, hops=2, chains=3, distractors=6, vocab=96, g=g, edge_parity=1)
    for i in range(24):
        seq_tr = tr.tokens[i].tolist()
        seq_ev = ev.tokens[i].tolist()
        assert oracle_solve_kv(seq_tr, hop_depth=2) == int(tr.answers[i])
        assert oracle_solve_kv(seq_ev, hop_depth=2) == int(ev.answers[i])
        # Verify 1-hop alone CANNOT match 2-hop answer
        assert oracle_solve_kv(seq_tr, hop_depth=1) == int(tr.hop_targets[i, 0])
        assert oracle_solve_kv(seq_tr, hop_depth=1) != int(tr.answers[i])
        # Verify edge parity constraint strictly separates train vs eval (k0, k1) pairs
        k0_tr = seq_tr[int(tr.answer_positions[i])]
        k1_tr = int(tr.hop_targets[i, 0])
        k0_ev = seq_ev[int(ev.answer_positions[i])]
        k1_ev = int(ev.hop_targets[i, 0])
        assert (k0_tr + k1_tr) % 2 == 0
        assert (k0_ev + k1_ev) % 2 == 1


def test_fixed_conditional_and_temporal_override_have_no_shortcuts():
    g = torch.Generator().manual_seed(33)
    bc = fixed_conditional_batch(16, pairs=4, distractors=6, vocab=80, g=g)
    bt = de_shortcutted_temporal_override_batch(16, records=4, distractors=12, vocab=80, g=g)
    for i in range(16):
        assert oracle_solve_kv(bc.tokens[i].tolist(), has_cond=True) == int(bc.answers[i])
        assert oracle_solve_kv(bt.tokens[i].tolist(), hop_depth=1) == int(bt.answers[i])
    # Verify overwritten key is NOT always the first token before shuffle/query
    assert len(set(bt.tokens[i, int(bt.answer_positions[i])] for i in range(16))) >= 4


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(192, 192)
    assert 0.97 < lo < 0.99 and hi == 1.0
    lo2, hi2 = wilson_interval(0, 100)
    assert lo2 == 0.0 and hi2 < 0.05

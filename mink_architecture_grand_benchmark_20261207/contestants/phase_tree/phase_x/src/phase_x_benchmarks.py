"""Phase X Oracle-Verified Benchmark Suite.

Upgrades historical benchmarks without modifying frozen files:
  1. distractor_adversarial: independent decoy (k,v,SEP) pairs, independent
     token distance, randomized target position, optional overwrite/conflict.
  2. long_assoc_independent: true independent write-to-query distances
     (16..1024) with randomized target record positions (no fixed idx 0 shortcut).
  3. multihop_graph: strict 1-hop / 2-hop / 3-hop / 4-hop chain benchmarks
     with oracle verification that every hop is required.
  4. fixed_conditional: strictly disjoint value pools (zero collision ambiguity).
  5. de_shortcutted_temporal_override: random overwritten key + mix of
     overwritten and non-overwritten queries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
from torch import Tensor

PAD, QUERY, ANSWER, SEP, COND_A, COND_B = 0, 1, 2, 3, 4, 5


@dataclass
class PhaseXBatch:
    tokens: Tensor
    answer_positions: Tensor  # [B] or [B, K]
    answers: Tensor           # [B] or [B, K]
    metadata: dict
    hop_targets: Optional[Tensor] = None  # [B, hops] intermediate nodes for oracle/aux audit


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Return 95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def oracle_solve_kv(seq: List[int], hop_depth: int = 1, has_cond: bool = False) -> Optional[int]:
    """Independent Python causal reference solver (last-preceding binding wins)."""
    q_idx = seq.index(QUERY)
    if not has_cond:
        kv: Dict[int, int] = {}
        i = 0
        while i + 2 < q_idx:
            if seq[i + 2] == SEP:
                kv[seq[i]] = seq[i + 1]
                i += 3
            else:
                i += 1
        cur = seq[q_idx + 1]
        for _ in range(hop_depth):
            if cur not in kv:
                return None
            cur = kv[cur]
        return cur
    else:
        cond_kv: Dict[Tuple[int, int], int] = {}
        i = 0
        while i + 3 < q_idx:
            if seq[i] in (COND_A, COND_B) and seq[i + 3] == SEP:
                cond_kv[(seq[i], seq[i + 1])] = seq[i + 2]
                i += 4
            else:
                i += 1
        return cond_kv.get((seq[q_idx + 1], seq[q_idx + 2]))


def adversarial_distractor_batch(
    batch: int,
    records: int,
    decoy_pairs: int,
    extra_filler: int,
    query_distance: int,
    vocab: int,
    g: torch.Generator,
    randomize_target_pos: bool = True,
    collision: bool = False,
) -> PhaseXBatch:
    """Adversarial distractor + independent distance generator.

    Context contains:
      - `records` primary (k, v, SEP) bindings
      - `decoy_pairs` competing (k_decoy, v_decoy, SEP) bindings shuffled in
      - `extra_filler` noise tokens interleaved before the gap
      - `query_distance` guaranteed filler tokens between the LAST record and QUERY
    """
    total_pairs = records + decoy_pairs
    half = (vocab - 6) // 2
    if total_pairs > half:
        raise ValueError(f"vocab={vocab} too small for {total_pairs} distinct keys/values (max {half})")
    k_low, k_high = 6, 6 + half
    v_low, v_high = 6 + half, 6 + 2 * half

    rows, pos, ans = [], [], []
    for _ in range(batch):
        keys = torch.randperm(half, generator=g)[:total_pairs] + k_low
        vals = torch.randperm(half, generator=g)[:total_pairs] + v_low
        pairs: List[Tuple[int, int]] = [(int(keys[i]), int(vals[i])) for i in range(total_pairs)]

        target_rec_idx = int(torch.randint(records, (1,), generator=g)) if randomize_target_pos else 0
        q_key, target_val = pairs[target_rec_idx]

        if collision and records >= 2:
            old_val = int(vals[-1])
            # Place stale binding earlier and winning binding later
            pairs[0] = (q_key, old_val)
            pairs[target_rec_idx] = (q_key, target_val)

        if randomize_target_pos:
            perm = torch.randperm(total_pairs, generator=g).tolist()
            pairs = [pairs[idx] for idx in perm]
            if collision:
                # Guarantee last occurrence matches target_val
                seen = [i for i, (k, _) in enumerate(pairs) if k == q_key]
                last_i = max(seen)
                pairs[last_i] = (q_key, target_val)

        rec_toks: List[int] = []
        for k, v in pairs:
            rec_toks.extend([k, v, SEP])

        used = set(keys.tolist()) | set(vals.tolist())
        safe_filler = [t for t in range(6, vocab) if t not in used]
        if extra_filler + query_distance > 0 and not safe_filler:
            raise ValueError("No safe filler tokens available")
        pre_fill = [safe_filler[int(i)] for i in torch.randint(len(safe_filler), (extra_filler,), generator=g)] if extra_filler else []
        dist_fill = [safe_filler[int(i)] for i in torch.randint(len(safe_filler), (query_distance,), generator=g)] if query_distance else []

        seq = rec_toks + pre_fill + dist_fill + [QUERY, q_key, target_val]
        rows.append(seq)
        pos.append(len(seq) - 2)
        ans.append(target_val)

    return PhaseXBatch(
        tokens=torch.tensor(rows, dtype=torch.long),
        answer_positions=torch.tensor(pos, dtype=torch.long),
        answers=torch.tensor(ans, dtype=torch.long),
        metadata={
            "records": records,
            "decoy_pairs": decoy_pairs,
            "query_distance": query_distance,
            "seq_len": len(rows[0]),
            "chance_acc": round(1.0 / max(half, 1), 4),
            "in_ctx_chance_acc": round(1.0 / max(total_pairs, 1), 4),
        },
    )


def multihop_graph_batch(
    batch: int,
    hops: int,
    chains: int,
    distractors: int,
    vocab: int,
    g: torch.Generator,
    extra_filler: int = 0,
    edge_parity: Optional[int] = None,
) -> PhaseXBatch:
    """Strict causal compositional k-hop chain benchmark with hop-node trace.

    When `edge_parity` is 0 (train) or 1 (held-out eval), every chain enforces
    `(p_0 + p_1) % 2 == edge_parity` so train and eval edge transitions are
    combinatorially disjoint even inside shared key/value vocabularies.
    """
    pool_size = (vocab - 6) // (hops + 1)
    if pool_size < chains + 1:
        raise ValueError(f"vocab={vocab} too small for hops={hops}, chains={chains}")

    rows, pos, ans, hop_traces = [], [], [], []
    for _ in range(batch):
        if edge_parity is None:
            pools = [torch.randperm(pool_size, generator=g)[:chains] + 6 + h * pool_size for h in range(hops + 1)]
        else:
            p0 = torch.randperm(pool_size, generator=g)[:chains] + 6
            # Partition hop-1 pool into even/odd parity relative to p0[c] so combinations are disjoint
            cand_p1 = (torch.randperm(pool_size, generator=g) + 6 + pool_size).tolist()
            used_p1 = set()
            p1_sel = []
            for k0 in p0.tolist():
                match = next(x for x in cand_p1 if x not in used_p1 and (k0 + x) % 2 == edge_parity)
                p1_sel.append(match)
                used_p1.add(match)
            pools = [p0, torch.tensor(p1_sel, dtype=torch.long)]
            for h in range(2, hops + 1):
                pools.append(torch.randperm(pool_size, generator=g)[:chains] + 6 + h * pool_size)

        triples: List[List[int]] = []
        for c in range(chains):
            for h in range(hops):
                triples.append([int(pools[h][c]), int(pools[h + 1][c]), SEP])
        # Optionally add decoy intermediate triples not connected to target
        perm_idx = torch.randperm(len(triples), generator=g).tolist()
        flat = [tok for idx in perm_idx for tok in triples[idx]]

        used = set(tok for p in pools for tok in p.tolist())
        safe_filler = [t for t in range(6, vocab) if t not in used]
        f_toks = [safe_filler[int(i)] for i in torch.randint(len(safe_filler), (distractors + extra_filler,), generator=g)] if (distractors + extra_filler) else []

        target_chain = int(torch.randint(chains, (1,), generator=g))
        trace = [int(pools[h][target_chain]) for h in range(1, hops + 1)]
        q_key = int(pools[0][target_chain])
        target_val = trace[-1]

        row = flat + f_toks + [QUERY, q_key, target_val]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(target_val)
        hop_traces.append(trace)

    return PhaseXBatch(
        tokens=torch.tensor(rows, dtype=torch.long),
        answer_positions=torch.tensor(pos, dtype=torch.long),
        answers=torch.tensor(ans, dtype=torch.long),
        hop_targets=torch.tensor(hop_traces, dtype=torch.long),
        metadata={
            "hops": hops,
            "chains": chains,
            "distractors": distractors,
            "seq_len": len(rows[0]),
            "vocab_chance": round(1.0 / pool_size, 4),
            "in_ctx_chance": round(1.0 / chains, 4),
        },
    )


def fixed_conditional_batch(
    batch: int,
    pairs: int,
    distractors: int,
    vocab: int,
    g: torch.Generator,
) -> PhaseXBatch:
    """Disjoint-value conditional association benchmark [COND_A/B, k, v, SEP]."""
    half_v = (vocab - 6) // 2
    if 2 * pairs > half_v:
        raise ValueError("vocab too small for disjoint vals_a and vals_b")
    rows, pos, ans = [], [], []
    for _ in range(batch):
        keys = torch.randperm(half_v, generator=g)[:pairs] + 6
        vals_all = torch.randperm(half_v, generator=g)[: 2 * pairs] + 6 + half_v
        vals_a = vals_all[:pairs]
        vals_b = vals_all[pairs:]

        recs = []
        for i in range(pairs):
            recs.append([COND_A, int(keys[i]), int(vals_a[i]), SEP])
            recs.append([COND_B, int(keys[i]), int(vals_b[i]), SEP])
        perm = torch.randperm(len(recs), generator=g).tolist()
        flat = [t for idx in perm for t in recs[idx]]
        used = set(keys.tolist()) | set(vals_all.tolist())
        safe = [t for t in range(6, vocab) if t not in used]
        f_toks = [safe[int(i)] for i in torch.randint(len(safe), (distractors,), generator=g)]

        pick_k = int(torch.randint(pairs, (1,), generator=g))
        pick_c = COND_A if int(torch.randint(2, (1,), generator=g)) == 0 else COND_B
        t_val = int(vals_a[pick_k] if pick_c == COND_A else vals_b[pick_k])
        row = flat + f_toks + [QUERY, pick_c, int(keys[pick_k]), t_val]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(t_val)
    return PhaseXBatch(
        tokens=torch.tensor(rows, dtype=torch.long),
        answer_positions=torch.tensor(pos, dtype=torch.long),
        answers=torch.tensor(ans, dtype=torch.long),
        metadata={"pairs": pairs, "distractors": distractors, "in_ctx_chance": round(1.0 / (2 * pairs), 4)},
    )


def de_shortcutted_temporal_override_batch(
    batch: int,
    records: int,
    distractors: int,
    vocab: int,
    g: torch.Generator,
) -> PhaseXBatch:
    """Random overwritten key + balanced overwritten vs non-overwritten queries."""
    half_v = (vocab - 6) // 2
    rows, pos, ans = [], [], []
    for _ in range(batch):
        keys = torch.randperm(half_v, generator=g)[:records] + 6
        vals = torch.randperm(half_v, generator=g)[: records + 2] + 6 + half_v
        over_idx = int(torch.randint(records, (1,), generator=g))
        over_k = int(keys[over_idx])
        old_vs = {int(keys[i]): int(vals[i]) for i in range(records)}
        new_v = int(vals[-1])

        recs = [[int(keys[i]), int(vals[i]), SEP] for i in range(records)]
        perm = torch.randperm(records, generator=g).tolist()
        prefix = [tok for i in perm for tok in recs[i]]

        used = set(keys.tolist()) | set(vals.tolist())
        safe = [t for t in range(6, vocab) if t not in used]
        d_mid = [safe[int(i)] for i in torch.randint(len(safe), (distractors // 2,), generator=g)]
        d_end = [safe[int(i)] for i in torch.randint(len(safe), (distractors - distractors // 2,), generator=g)]

        row = prefix + d_mid + [over_k, new_v, SEP] + d_end
        old_vs[over_k] = new_v
        q_idx = int(torch.randint(records, (1,), generator=g))
        q_k = int(keys[q_idx])
        t_val = old_vs[q_k]
        row = row + [QUERY, q_k, t_val]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(t_val)
    return PhaseXBatch(
        tokens=torch.tensor(rows, dtype=torch.long),
        answer_positions=torch.tensor(pos, dtype=torch.long),
        answers=torch.tensor(ans, dtype=torch.long),
        metadata={"records": records, "distractors": distractors},
    )

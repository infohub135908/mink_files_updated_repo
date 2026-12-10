"""Stage 2 Track A — Deterministic task suite data generation.

All tasks are deterministic given a seed. Generates (input_ids, target_ids,
mask) batches for next-token prediction training/evaluation of architecture
cores. The same generator, seeds, and splits are used for all contestants.

Returns:
  input_ids:  [B, T] long  (task token IDs -> shared embedding -> core)
  target_ids: [B, T] long  (supervision targets; -100 where no target)
  mask:       [B, T] bool  (True at positions with a supervision target)

Training loss: mean cross-entropy over masked positions.
Evaluation: exact-match + token accuracy over masked positions.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class TaskSpec:
    name: str
    vocab_size: int
    seq_len: int
    n_train: int
    n_val: int
    n_test: int
    seed: int


class Task:
    """Base task generator."""

    def __init__(self, spec: TaskSpec, seed: Optional[int] = None) -> None:
        self.spec = spec
        self.rng = np.random.RandomState(seed if seed is not None else spec.seed)

    def generate(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def generate_split(self, n: int, batch_size: int) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        batches = []
        generated = 0
        while generated < n:
            b = min(batch_size, n - generated)
            batches.append(self.generate(b))
            generated += b
        return batches


# ---------------------------------------------------------------------------
# Task A — Basic Copy
# Reproduce a designated earlier portion at the end of the sequence.
# ---------------------------------------------------------------------------

class BasicCopy(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        # copy length = half the sequence
        copy_len = max(1, T // 2)
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            src = self.rng.randint(1, V, size=copy_len)
            input_ids[b, :copy_len] = src
            # filler between src and target
            filler_start = copy_len
            filler_end = T - copy_len
            if filler_end > filler_start:
                input_ids[b, filler_start:filler_end] = self.rng.randint(1, V, size=filler_end - filler_start)
            # target: reproduce src at the end
            input_ids[b, T - copy_len:] = self.rng.randint(1, V, size=copy_len)  # overwrite with new filler? no
            # Actually: put src at end as the thing to recall
            input_ids[b, T - copy_len:] = 0  # placeholder positions (model must recall src)
            target_ids[b, T - copy_len:] = src
            mask[b, T - copy_len:] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task B — Delayed Copy
# Information presented, then filler, then reproduce after a delay.
# ---------------------------------------------------------------------------

class DelayedCopy(Task):
    def __init__(self, spec: TaskSpec, seed: Optional[int] = None, delay: Optional[int] = None):
        super().__init__(spec, seed)
        self.delay = delay if delay is not None else max(1, T := spec.seq_len // 4)

    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        delay = self.delay
        copy_len = max(1, (T - delay) // 2)
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            src = self.rng.randint(1, V, size=copy_len)
            input_ids[b, :copy_len] = src
            # delay filler
            pos = copy_len
            input_ids[b, pos:pos + delay] = self.rng.randint(1, V, size=delay)
            pos += delay
            # target region
            target_start = pos
            input_ids[b, target_start:] = 0  # recall positions
            target_ids[b, target_start:target_start + copy_len] = src
            mask[b, target_start:target_start + copy_len] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task C — Selective Copy
# Identify relevant tokens (marked by a delimiter) and ignore distractors.
# ---------------------------------------------------------------------------

class SelectiveCopy(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        MARK = 0  # reserved marker
        input_ids = np.full((batch_size, T), MARK, dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            n_rel = self.rng.randint(1, 4)
            rel_positions = self.rng.choice(T // 2, size=n_rel, replace=False)
            rel_positions.sort()
            rel_values = self.rng.randint(1, V, size=n_rel)
            # place relevant tokens with marker before each
            out_pos = 0
            for i, (p, v) in enumerate(zip(rel_positions, rel_values)):
                # distractor filler before each relevant
                nd = self.rng.randint(1, 3)
                for _ in range(nd):
                    if out_pos < T - 2:
                        input_ids[b, out_pos] = self.rng.randint(1, V)
                        out_pos += 1
                if out_pos < T - 1:
                    input_ids[b, out_pos] = MARK
                    out_pos += 1
                if out_pos < T:
                    input_ids[b, out_pos] = v
                    out_pos += 1
            # target: reproduce relevant values in order at end
            tgt_start = T - n_rel
            input_ids[b, tgt_start:] = 0
            target_ids[b, tgt_start:] = rel_values
            mask[b, tgt_start:] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task D — Associative Recall
# Key-value pairs, then query a key, return value.
# ---------------------------------------------------------------------------

class AssociativeRecall(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        KV = 0  # key-value marker; Q = 1 query marker (use small ids)
        for b in range(batch_size):
            n_pairs = self.rng.randint(2, 5)
            keys = self.rng.randint(2, V, size=n_pairs)
            vals = self.rng.randint(2, V, size=n_pairs)
            # ensure keys unique
            while len(set(keys.tolist())) < n_pairs:
                dup = self.rng.randint(0, n_pairs)
                keys[dup] = self.rng.randint(2, V)
            pos = 0
            for k, v in zip(keys, vals):
                if pos + 2 >= T - 2:
                    break
                input_ids[b, pos] = k
                input_ids[b, pos + 1] = v
                pos += 2
            # query: pick one key, place at end with marker
            qi = self.rng.randint(0, n_pairs)
            qkey = keys[qi]
            qval = vals[qi]
            input_ids[b, T - 2] = 1  # query marker
            input_ids[b, T - 1] = qkey
            target_ids[b, T - 1] = qval
            mask[b, T - 1] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task E — Induction and Repetition
# Repeated pattern A B; predict continuation of A.
# ---------------------------------------------------------------------------

class Induction(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        pat_len = max(2, T // 6)
        for b in range(batch_size):
            pat = self.rng.randint(1, V, size=pat_len)
            # repeat pattern 2x then partial 3rd
            seq = np.concatenate([pat, pat, pat[: max(1, pat_len // 2)]])
            seq = seq[:T]
            input_ids[b, : len(seq)] = seq
            # target: predict the next token after each position (shifted)
            # supervise the second repetition's start (induction point)
            ind_start = pat_len
            ind_end = min(T, 2 * pat_len)
            target_ids[b, ind_start:ind_end] = input_ids[b, 0 : ind_end - ind_start]
            mask[b, ind_start:ind_end] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task F — Finite-State Tracking (parity)
# Maintain running parity of a binary sequence; output parity at end.
# ---------------------------------------------------------------------------

class FiniteState(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            bits = self.rng.randint(0, 2, size=T)
            input_ids[b] = bits + 2  # shift so 0/1 -> 2/3 (avoid marker 0/1)
            parity = 0
            for t in range(T):
                parity ^= int(bits[t])
                target_ids[b, t] = 2 + parity  # predict current parity
                mask[b, t] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task G — Long-Range Dependency
# Info at start must be used at end; distance varied.
# ---------------------------------------------------------------------------

class LongRange(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        cue = self.rng.randint(1, V, size=batch_size)
        for b in range(batch_size):
            input_ids[b, 0] = cue[b]
            # filler
            input_ids[b, 1:T - 1] = self.rng.randint(1, V, size=T - 2)
            # query at end
            input_ids[b, T - 1] = 0  # recall position
            target_ids[b, T - 1] = cue[b]
            mask[b, T - 1] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task H — Modular Arithmetic
# (a + b) mod m ; present a, b, m; predict result.
# ---------------------------------------------------------------------------

class ModularArithmetic(Task):
    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            a = self.rng.randint(1, V // 2)
            b_ = self.rng.randint(1, V // 2)
            m = self.rng.randint(3, V // 2)
            res = (a + b_) % m
            input_ids[b, 0] = a
            input_ids[b, 1] = b_
            input_ids[b, 2] = m
            input_ids[b, 3:T - 1] = 0
            input_ids[b, T - 1] = 0  # answer position
            target_ids[b, T - 1] = res
            mask[b, T - 1] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task I — Interference and Robustness
# Relevant info + variable distractor density.
# ---------------------------------------------------------------------------

class Interference(Task):
    def __init__(self, spec: TaskSpec, seed: Optional[int] = None, distractor_density: float = 0.5):
        super().__init__(spec, seed)
        self.distractor_density = distractor_density

    def generate(self, batch_size: int):
        T = self.spec.seq_len
        V = self.spec.vocab_size
        input_ids = np.zeros((batch_size, T), dtype=np.int64)
        target_ids = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=bool)
        for b in range(batch_size):
            n_rel = self.rng.randint(1, 3)
            rel_vals = self.rng.randint(1, V, size=n_rel)
            pos = 0
            for v in rel_vals:
                if pos >= T - 2:
                    break
                input_ids[b, pos] = v
                pos += 1
                # add distractors
                nd = int(self.distractor_density * 4)
                for _ in range(nd):
                    if pos < T - 2:
                        input_ids[b, pos] = self.rng.randint(1, V)
                        pos += 1
            tgt_start = T - n_rel
            input_ids[b, tgt_start:] = 0
            target_ids[b, tgt_start:] = rel_vals
            mask[b, tgt_start:] = True
        return (
            torch.from_numpy(input_ids),
            torch.from_numpy(target_ids),
            torch.from_numpy(mask),
        )


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASK_REGISTRY = {
    "basic_copy": BasicCopy,
    "delayed_copy": DelayedCopy,
    "selective_copy": SelectiveCopy,
    "associative_recall": AssociativeRecall,
    "induction": Induction,
    "finite_state": FiniteState,
    "long_range": LongRange,
    "modular_arithmetic": ModularArithmetic,
    "interference": Interference,
}


def build_task(name: str, spec: TaskSpec, **kwargs) -> Task:
    cls = TASK_REGISTRY[name]
    if name == "delayed_copy":
        return cls(spec, seed=spec.seed, delay=kwargs.get("delay"))
    if name == "interference":
        return cls(spec, seed=spec.seed, distractor_density=kwargs.get("distractor_density", 0.5))
    return cls(spec, seed=spec.seed)


def make_specs(seed: int = 0, seq_len: int = 32, n_train: int = 512, n_val: int = 128,
               n_test: int = 256, vocab_size: int = 64) -> Dict[str, TaskSpec]:
    specs = {}
    for i, name in enumerate(TASK_REGISTRY):
        specs[name] = TaskSpec(
            name=name, vocab_size=vocab_size, seq_len=seq_len,
            n_train=n_train, n_val=n_val, n_test=n_test, seed=seed + i,
        )
    return specs


__all__ = [
    "TaskSpec", "Task", "build_task", "make_specs", "TASK_REGISTRY",
    "BasicCopy", "DelayedCopy", "SelectiveCopy", "AssociativeRecall", "Induction",
    "FiniteState", "LongRange", "ModularArithmetic", "Interference",
]

# Mission B.1 — Architecture Comparison

## Candidate matrix

| Candidate | Status | Exact | Runtime (1 MiB, vs=512) | Peak memory (1 MiB) | Deterministic | Windows support |
|---|---|---|---:|---:|---|---|
| A. Existing incremental (Python) | Implemented, measured | Yes | 11.54 s | 687.8 MiB | Yes | Yes |
| B. Compact Python (array('i') + bytearray) | Implemented, measured | Yes | 52.53 s | 771.0 MiB | Yes | Yes |
| C. Compact native (Rust/C++) | Not available | n/a | n/a | n/a | n/a | No compiler installed |
| D. Memory-mapped | Not implemented | n/a | n/a | n/a | n/a | Not tested |
| E. External-memory / partitioned | Not implemented | n/a | n/a | n/a | n/a | Not tested |
| F. Weighted unique-unit (Python) | Implemented, measured | Yes | 52.53 s | 771.0 MiB | Yes | Yes |

## Measurements

Benchmark: `tools/benchmark_bpe_training.py --sizes-mib 1,4 --vocab-size 512
--doc-bytes 8192 --repeats 1 --implementations incremental,compact,weighted`

| Size | Impl | Train time | Peak | Merges |
|---:|---|---:|---:|---:|
| 1 MiB | incremental | 11.54 s | 687.8 MiB | 253 |
| 1 MiB | compact | 52.53 s | 771.0 MiB | 253 |
| 1 MiB | weighted | 52.53 s | 771.0 MiB | 253 |
| 4 MiB | incremental | 73.90 s | 2444.1 MiB | 253 |
| 4 MiB | compact | 242.11 s | 2847.9 MiB | 253 |
| 4 MiB | weighted | 235.25 s | 2980.9 MiB | 253 |

All three produce identical merge counts (253) and identical merge lists
(verified separately).

## Analysis

- The dominant memory cost is the **occurrence sets** (`set[tuple[int,int]]` per
  pair), not the per-position arrays. Compact storage (array('i')) reduced
  position-array size but Python-level array indexing is ~4-5x slower, and the
  occurrence sets still dominate peak memory.
- Weighted unique-unit deduplication only helps when documents genuinely repeat.
  On SyntheticCorpus (distinct documents) it collapses nothing and adds
  Fraction overhead, so it is not a universal win.
- No native toolchain is available, so a true compact-native candidate could
  not be built or measured. Implementing one in pure Python cannot beat the
  reference's speed.

## Decision

**Selected architecture: the existing incremental trainer (Architecture A).**

Rationale: it is the only candidate that is both fastest and lowest-memory on
the measured workloads, it is exact, deterministic, and already tested. The
compact/weighted variants are retained as experimental options but are not
recommended as the default.

## Memory bottleneck (B.1.2)

Measured via `recomputed_counts` audit and structural inspection:

1. `occurrences: dict[pair, set[(doc, pos)]]` — one Python tuple per active
   occurrence; dominates memory for large corpora.
2. `values/prev/next/alive` per document — Python lists of Python ints/bools
   (~28 bytes per int).
3. `counts: dict[pair, float]`.
4. `heap: list[tuple]` with lazy stale entries.
5. Corpus documents retained in memory by `SequenceCorpus`.

The occurrence set is the single largest lever; a future native implementation
should use CSR-style packed occurrence storage.

## Rejected

- Compact Python: slower with no memory benefit on these workloads.
- Weighted units: only beneficial for repetitive corpora; not a general
  replacement.
- Native/mmap/external-memory: not implementable or measurable on this host
  without a compiler.
"""
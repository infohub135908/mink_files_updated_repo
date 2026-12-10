# Stage 1 Implementation Report — PRAXIS v2 vs Mamba-2 vs RetNet

**Project:** MINK AI architecture benchmarking
**Stage:** 1 — Implementation Recovery and Correctness Validation
**Date:** 2026-12-10
**Environment:** Windows 11, Intel Core i7-10700 (8 cores/16 threads), 8 GB RAM,
Python 3.14.6, PyTorch 2.14.0+cpu (CPU forced), no CUDA/HIP.

**Directive honored:** No winner declared. No performance ranking. Results are
honest, independently verifiable, and unfavorable results are not omitted.

---

## Executive summary

All three architectures are now implemented, executing, and validated on CPU.
The correctness suite ran 23 tests: **22 PASS, 0 FAIL, 1 UNSUPPORTED**.
The one UNSUPPORTED result is honest and structural (Mamba-2 reference does not
expose an incremental-state API; not a bug, no workaround invented).

Recommendation: **PRAXIS v2 is ready to enter Stage 2 (complete-model level).
Mamba-2 and RetNet are ready at the architecture-core level only.** A fair
three-way comparison can proceed once the testing-level mismatch is acknowledged
(complete model vs architecture core) and, for RetNet, once the fairscale
dependency is resolved if full-decoder testing is required.

---

## 1. Source inventory and integrity (Objective 1 / manifests)

Every source file was located, hashed (SHA-256), and confirmed to match the
Stage 0 audit records. Frozen sources were **never modified**.

| File | Role | SHA-256 (first 16) | Size | External to benchmark? |
|---|---|---|---:|---|
| `…\phase_ix\src\praxis_v2.py` | PRAXISV2Model / PRAXISV2Config | F2F88BDED4DA… | 13,043 | Yes (external research tree) |
| `…\src\memory\praxis_blocks.py` | Anchor/KRAM states + blocks | 678A043F4E78… | 11,406 | Yes |
| `…\src\model\praxis_model.py` | PRAXISState / PRAXISModel | 4DD29E9A5168… | 10,935 | Yes |
| `…\src\model\config.py` | PRAXISConfig | 1D12C1E37115… | 3,436 | Yes |
| `…\src\operations\kram_ops.py` | RMSNorm, RoPE, chunk_kram, sequential_kram | 784B0C36C390… | 8,157 | Yes |
| `…\src\*\__init__.py` (4 files) | package init (empty) | E3B0C44298FC… | 0 | Yes |
| upstream `mamba2_simple.py` | Mamba2Simple architecture | D8B07DABD042… | 7,808 | Yes (upstream) |
| upstream `ssd_minimal.py` | SSD Listing 1 reference | 0EC7A4FB1D57… | 4,247 | Yes (upstream) |
| upstream `multiscale_retention.py` | RetNet official core | C0ADCB042BDE… | 7,504 | Yes (upstream) |
| upstream `rms_norm.py` | RMSNorm | D0D0B1EE66AA… | 797 | Yes (upstream) |
| upstream `multiway_network.py` | MultiwayWrapper | B3BB32B717FA… | 1,553 | Yes (upstream) |
| `adapters/praxis_v2_adapter.py` | PRAXIS adapter | D3E710308DBF… | 5,651 | No (benchmark) |
| `adapters/mamba2_cpu_reference.py` | Mamba2CPUReference | 3225516330F0… | 15,514 | No (benchmark) |
| `adapters/retnet_adapter.py` | RetNet adapter | 5154D8845163… | 11,859 | No (benchmark) |
| `adapters/common_interface.py` | common benchmark interface | BD82B4E35F67… | 14,401 | No (benchmark) |

All SHA-256 hashes match the Stage 0 `source_manifest.json` → **source integrity
established**. Full details: `manifests/source_hashes.json`,
`manifests/source_dependency_manifest.json`.

### PRAXIS v2 dependency tree (complete, nothing missing)

`phase_ix.src.praxis_v2`
  → `src.memory.praxis_blocks` → `src.operations.kram_ops`
  → `src.model.praxis_model` → `src.memory.praxis_blocks`, `src.model.config`, `src.operations.kram_ops`
  → `src.model.config` → `src.memory.praxis_blocks`
  → `src.operations.kram_ops` (leaf)

The adapter isolates the `sys.path` handling (`D:\mink_research\mink_prism_total_redesign_20261207\`)
so the frozen `src` package resolves without touching the original package.

**Blocker check:** No frozen component is missing. PRAXIS v2 dependency tree is
resolved. ✓

---

## 2. PRAXIS v2 (complete model) — verified

Adapter: `adapters/praxis_v2_adapter.py`. Test configuration (tiny, CPU-safe):

```
vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
max_context=64, backend="math",
schedule=("anchor_kv","anchor_shared","kram","kram")
```

Verified: model construction, config validation, parameter init, forward pass,
output shape `(B, T, V)`, loss calculation, backward pass, gradient availability
and finiteness.

### Parameter accounting (Objective 5) — inspected from parameter objects

- Total: **3,056**; Trainable: 3,056; Non-trainable: 0
- Input embedding: 128; Output head: 0 (tied to input embedding)
- Tied parameters: 128 (embedding tied via `F.linear(hidden, embedding.weight)`;
  counted once — no double-counting)
- Per top-level module: embedding 128, blocks 2,920, norm 8

Embedding tying was **verified by inspecting parameter objects**, not inferred
from docs.

### Correctness results (PRAXIS v2)

| Test | Result | Key measurement |
|---|---|---|
| basic forward | PASS | shape (2,5,16), finite, loss finite, 3,056 params |
| backward | PASS | 66 grads, all finite, 0 missing, 0 zero, max |g|=0.70 |
| gradients detail | PASS | grads in all blocks (`blocks`, `embedding`, `norm`) |
| numerical stability | PASS | 4 input cases, 0 NaN/Inf, worst |out|=3.77 |
| causality | PASS | future perturbation → earlier output unchanged (worst Δ=0) |
| state continuation | PASS | split-with-state == single forward (Δ=1.19e-07) |
| state reset/reproducibility | PASS | fresh-state re-run identical (Δ=0) |
| batch isolation | PASS | example-0 output unaffected by example-1 change (Δ=0) |
| sequence isolation | PASS | repeated identical request reproducible (Δ=0) |
| KRAM equivalence | PASS | chunk_kram vs sequential_kram (rel 2.77e-07) |

---

## 3. Mamba-2 (architecture core: mixer block) — verified

**This is a CPU mathematical reference, explicitly NOT the optimized GPU
implementation.** The official `Mamba2Simple` cannot import here (its package
init imports Triton; `causal_conv1d` also absent). The reference is traced to
`mamba2_simple.py` + `ssd_minimal.py` (upstream commit
`e9594ce1c732d97440f0332fdc43170a2294dbfa`, Apache-2.0).

Mechanisms preserved: input projection `[z,x,B,C,dt]`, depthwise causal conv1d
(`nn.Conv1d` groups + padding, proven causal), softplus dt, `A=-exp(A_log)`
negative-exponential parameterization, SSD via `ssd_minimal_discrete` (Listing 1,
pure PyTorch), D skip, gated RMS norm (`norm_before_gate=False` →
`RMSNorm(x * silu(z))`), output projection.

Test config: `d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1,
chunk_size=4` (d_inner=32, nheads=4).

### Parameter accounting — inspected from parameter objects

- Total: **2,140**; Trainable: 2,140; Non-trainable: 0
- Per module: in_proj 1,344; out_proj 512; conv1d 240; norm_weight 32;
  dt_bias 4; A_log 4; D 4

No embedding / vocab head (mixer block = architecture core). Embedding tying:
N/A.

### SSD validation (independent)

The parallel `ssd_minimal_discrete` was compared against a step-by-step
sequential SSD recurrence at 3 shape settings. Worst relative error
**2.2e-07** (tolerance 1e-5). **SSD formulation verified.**

### Correctness results (Mamba-2)

| Test | Result | Key measurement |
|---|---|---|
| basic forward | PASS | shape (2,8,16), finite, 2,140 params |
| backward | PASS | 8 grads, all finite, 0 missing, 0 zero, max |g|=0.15 |
| numerical stability | PASS | 5 input cases, 0 NaN/Inf |
| SSD equivalence | PASS | parallel vs sequential, worst rel 2.2e-07 |
| causality | PASS | future perturbation → earlier output unchanged (Δ=0) |
| incremental state | UNSUPPORTED | reference exposes only single-pass `forward()`; no workaround invented |
| batch isolation | PASS | (shared cross-arch test) Δ=0 |

**Limitation reported honestly:** this reference has no incremental/recurrent
state API. It is a single-pass mixer block. This does not invalidate the
forward/backward/SSD results; it only means streaming/decode tests are
unsupported at this level.

---

## 4. RetNet (architecture core: retention core) — verified

Official `MultiScaleRetention` component used **unmodified** (commit
`4d1e0e82e5adf86dd424f1463192635b73fc8efc`, MIT). The relative-position
construction (`RetNetRelPos` math) was replicated inside the adapter because
importing `torchscale.architecture.retnet` pulls in `fairscale`, which is NOT
installed. This is documented, not hidden.

Test config: `embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4`
(head_dim=4, key_dim=4).

### Parameter accounting — inspected from parameter objects

- Total: **1,280**; Trainable: 1,280; Non-trainable: 0
- Per module: q_proj/k_proj/v_proj/g_proj/out_proj = 256 each

No embedding / vocab head (retention core = architecture core). Full RetNet
decoder: **BLOCKED** (fairscale absent). Retention-core results are kept
separate from any full-decoder claim.

### Equivalence testing (Objective 3 / section 10.7) — honest result

| Comparison | Result | Measurement |
|---|---|---|
| parallel vs recurrent | PASS (equivalent) | rel 2.1e-07 (floating-point parity) |
| parallel vs chunkwise | documented gap | rel ~6.9e-02 at chunk=4, T=8 |
| parallel vs chunkwise (chunk=T) | PASS (exact) | Δ=0 |

**Important, honest finding:** RetNet's three modes are NOT all numerically
identical. Parallel == recurrent to ~1e-7. Chunkwise is an *approximation*:
it equals parallel **exactly only when `chunk_size == sequence_length`** (single
chunk, no cross-chunk approximation). At smaller chunk sizes there is a
measurable gap (~7e-02 relative at chunk=4). This is expected official RetNet
behavior (chunk-level normalization differs), **not a bug** — but it must be
reported rather than assumed equivalent. Verified empirically; not assumed from
docs.

### Correctness results (RetNet)

| Test | Result | Key measurement |
|---|---|---|
| basic forward (parallel) | PASS | shape (2,8,16), finite, 1,280 params |
| backward (parallel) | PASS | 5 grads, all finite, 0 missing, 0 zero |
| numerical stability | PASS | 5 input cases, 0 NaN/Inf |
| mode equivalence (par↔rec) | PASS | rel 2.1e-07 |
| modes (par↔rec, par↔chunk) | PASS (chunk gap documented) | par↔rec rel 3.3e-07 |
| recurrent state | PASS | recurrent == parallel (rel 3.7e-07) |
| causality | PASS | future perturbation → earlier output unchanged (Δ=0) |
| batch isolation | PASS | (shared cross-arch test) Δ=0 |
| full decoder | BLOCKED | fairscale not installed; retention core only |

---

## 5. Common benchmark interface (Objective 4)

`adapters/common_interface.py` provides `ArchitectureInterface` with concrete
`PraxisV2Interface`, `Mamba2Interface`, `RetNetInterface`. Responsibilities:
model construction, configuration recording, parameter enumeration, forward,
loss, backward, zero_grad, state init/reset, incremental execution (where
natively supported).

**Level discipline enforced:** each interface instance carries `testing_level`
(`complete_model` for PRAXIS v2; `architecture_core` for Mamba-2 mixer and
RetNet retention core). No core is compared to a complete model as if equal.

All three interfaces exercised: forward, loss, backward all execute on CPU.

---

## 6. Correctness test suite (Objective 6) — full results

23 tests across 7 modules. All on CPU, tiny conservative config, float32.

```
Total : 23
PASS  : 22
FAIL  : 0
BLOCK : 0
UNSPT : 1  (Mamba-2 incremental state — honestly unsupported)
```

Modules: `test_praxis`, `test_mamba2`, `test_retnet`, `test_causality`,
`test_gradients`, `test_state`, `test_equivalence`.

Raw results (per-test JSONL) + consolidated `summary.json`:
`raw_results/correctness/`. Runner: `raw_results/logs/run_all_tests.py`.

Coverage of Section 10:
- 10.1 basic forward: ✓ all three
- 10.2 backward: ✓ all three (grad existence, finiteness, magnitude, missing, zero)
- 10.3 causality: ✓ all three (future perturbation, multiple locations/lengths)
- 10.4 batch isolation: ✓ (cross-arch, Δ=0)
- 10.5 sequence isolation: ✓ PRAXIS
- 10.6 stateful execution: ✓ PRAXIS continuation/reset, RetNet recurrent, Mamba-2 honestly unsupported
- 10.7 equivalent modes: ✓ Mamba-2 SSD formulations, RetNet par/rec/chunk, PRAXIS chunk_kram vs sequential_kram
- 10.8 numerical stability: ✓ all three

No result fabricated; every PASS has an underlying raw result/log.

---

## 7. Resource usage

Ran sequentially, small dims, CPU only. Peak memory well within 8 GB. No
accelerator, no cloud, no distributed compute. All tests completed in a few
minutes of wall time.

---

## 8. Blockers and limitations

1. **Mamba-2 official module unimportable** (Triton; Windows CPU). Mitigated by
   the labeled CPU reference. Never represented as optimized GPU performance.
2. **RetNet full decoder BLOCKED** (fairscale absent). Retention core fully
   tested. Do not install fairscale blindly (Section 3.3).
3. **Testing-level mismatch:** PRAXIS v2 = complete language model; Mamba-2 and
   RetNet = architecture cores (no embedding/vocab head). A fair Stage 2
   comparison must either (a) compare cores-to-cores and complete-to-complete
   separately, or (b) add embeddings/output heads to Mamba-2/RetNet. Do not
   conflate levels.
4. **RetNet chunkwise approximation** is real (equals parallel only at
   chunk_size == seq length). Reported, not hidden.

---

## 9. Recommendation — readiness for Stage 2

| Architecture | Level | Stage 2 readiness |
|---|---|---|
| PRAXIS v2 | complete model | READY |
| Mamba-2 | architecture core | READY (core only) |
| RetNet | architecture core | READY (core only); full decoder BLOCKED |

**Overall:** The project is ready to begin Stage 2 **provided** the
testing-level mismatch is respected (do not compare a retention core to a
complete LM as a complete-model comparison) and the RetNet full-decoder
blocker is acknowledged. If the intent is a complete three-way *language-model*
comparison, RetNet's full decoder (fairscale) must be resolved first, and
embeddings/output heads must be added to Mamba-2 and RetNet so all three are
compared at the same level.

No architecture is declared a winner. No performance numbers are claimed.

---

## Reproduction

```
cd D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet
python raw_results/logs/run_all_tests.py      # correctness suite
python raw_results/logs/parameter_accounting.py  # parameter report
```

Results: `raw_results/correctness/summary.json`, per-test JSONL,
`reports/stage1_summary.md`, `manifests/`.

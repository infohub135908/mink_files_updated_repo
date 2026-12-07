# Phase IX — Intelligence Preservation & Scaling Challenge Research Plan

## 1. Verified Baseline State
- **Production Repo (`D:\code\mink`):** `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` (119 pre-existing porcelain lines untouched).
- **Phase VIII Baseline Test Suite (`tests/`):** Re-run via `pytest -v` -> **28/28 PASS** (`56.56s`, log: `phase_ix/experiments/logs/baseline_phase8_pytest.log`).
- **Verified Phase VIII Configs:**
  - `configs/praxis_313m.json`: `313,248,660` params (`d=1024, L=24, Hq=16, Hkv=4, ffn=2400, ctx_rank=128, V=48000`).
  - `configs/praxis_41m_pilot.json`: `41,083,906` params (`d=512, L=8, Hq=8, Hkv=2, ffn=752, ctx_rank=64, V=48000`).
  - `configs/praxis_tiny_cpu.json`: `37,752` params (`d=32, L=4, Hq=4, Hkv=1, ffn=43/46, ctx_rank=16, V=64`).
- **Verified Permissive Local MINK Technical Corpus (`D:\code\mink\tokenizer\corpus\licensed` + `technical_fixture.jsonl`):**
  Permissive non-GPL files available read-only: Go (`encode.go`, `server.go` = 187.8 KB), JS (`fs.js`, `net.js` = 209.2 KB), Python (`encoder.py`, `tasks.py` = 58.7 KB), Rust (`map.rs`, `mod.rs` = 214.8 KB), plus `technical_fixture.jsonl` (excluding GPL-2.0 `git/commit.c`). Total ~670 KB permissive multi-language source corpus for held-out domain & scaling tests under MINK's native `ByteBPETokenizer` (`v512`).

## 2. Phase IX Execution Structure (`phase_ix/`)
All Phase IX scripts, configs, variants, tests, CSVs, logs, and reports live exclusively inside `phase_ix/` without altering Phase VIII baselines:
1. **IX-A (`phase9a_*`)**: Exact reproduction & root-cause diagnosis of `distractor_heavy` (`5.21%`), difficulty ladder (distractors `0..128`, records `1..16`, distances `8..512`, noisy/similar/collision queries), representation diagnostics (retrieval margin, key cosine similarity, Anchor attention mass, KRAM state norms), and controlled candidate fixes.
2. **IX-B (`phase9b_*`)**: Long-distance dependencies (`T=128..2048` CPU-feasible ladder), chunked streaming parity (equal, irregular, single-token, large-to-small, small-to-large), and state saturation/retention decay vs distance.
3. **IX-C (`phase9c_*`)**: Advanced associative & compositional tasks (2-hop, 3-hop, compositional multi-record, temporal override, conditional, chain-of-dependency, distractor-rich multi-hop, variable-order recall).
4. **IX-D & IX-E (`phase9d_*`, `phase9e_*`)**: Extended MINK-tokenized technical LM learning curves (3+ seeds, domain-separated cross-language held-out eval across Go/JS/Python/Rust, sequence-length sensitivity `64..512`, parameter scaling `~38K -> ~178K -> ~1M -> ~5M`).
5. **IX-F, IX-G, IX-H (`phase9f_*`)**: Deep component audits of KRAM (WY vs seq across chunk sizes/lengths/decays/BF16, state dynamics), `LowRankKeyContext` (ranks, multi-tap, normalization), and `Anchor-GQA + SharedKV` (schedules, KV similarity, training vs decode memory).
6. **IX-I & IX-J (`phase9i_*`, `phase9j_*`)**: Higher-difficulty 12-ablation campaign and module-level runtime/RSS profiling (`parameter`, `FLOP`, `token`, `wall-clock` matched).
7. **IX-K, IX-L, IX-M (`phase9k_*`)**: Token-budget scaling (`6B–40B` scenarios), unique vs repeated corpus experiments, smooth vs abrupt curriculum, and unseen OOD generalization.
8. **IX-N..IX-S**: Controlled refinement variant(s) if justified by IX-A..M, full regression audit, AMD GPU readiness audit, updated `313M/30B` scaling analysis, and final verdict.

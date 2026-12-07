# Independent Token-Budget Research & Debate (MINK-PRAXIS 313M)

> **Epistemic Tagging:**
> - **Observed CPU Data:** Experiments `token_budget_scaling.csv`, `token_budget_repetition.csv`, and `token_budget_overtrain_curriculum.csv` executed on `i7-10700` CPU. Small-scale trends reveal diminishing returns, repetition collapse, and curriculum dynamics; they do **not** prove exact 300M validation losses.
> - **Verified Corpus Facts:** `CORPUS_RECONCILIATION.json` / `FINAL_MISSION_REPORT.md` confirm `44,592,208,994` UTF-8 bytes acquired across 42 datasets (human approval gates A-01..A-10 open; `0` accepted eligible bytes today; MINK token count `NOT_MEASURED`).
> - **Theoretical Estimates:** 313M FLOPs and MI300X wall-clock projections (`831.16M` fwd FLOPs/tok at $T=8192$, `2.493 GFLOPs/tok` 3× fwd+bwd, 1.3 PFLOP/s peak BF16).

---

## 1. Challenging Conventional Scaling Assumptions for MINK-PRAXIS 313M

`MINK-PRAXIS 313M` has **`313,248,660` total parameters**:
- Tied Embedding (`48,000 × 1024`): `49,152,000` params (**15.7%**)
- Non-Embedding Body (`24` layers + final norm): **`264,096,660` params** (**84.3%**)

### Does Chinchilla (20 tokens/param) apply blindly?
**No — for three distinct reasons:**
1. **Training-Compute Optimality $\ne$ Deployment-Scale Optimality:** Hoffmann et al. (2022) derived ~20 tokens/parameter (`~6.27B` tokens for 313M) by minimizing validation loss for a *fixed training FLOP budget* while freely varying *both* $N$ and $D$. When the deployment ceiling is fixed at $N \approx 300\text{M}$ (for fast local/edge or high-concurrency agent inference), training beyond Chinchilla ($50\times$–$100\times$ tokens/param, i.e., `15B`–`30B` tokens) trades extra one-time training compute for substantially stronger capability within the 300M footprint.
2. **Vocabulary-Adjusted Capacity:** ~49.2M parameters sit in the `48,000`-token embedding table. Against the `264.1M` body parameters, `6B` is `22.7×` body, `15B` is `56.8×` body, and `30B` is `113.6×` body.
3. **Architecture-Specific Efficiency:** Because `MINK-PRAXIS` reduces fwd FLOPs by `19.3%` at $T=8192$ (`27.9%` at $T=16384$) and exhibited faster early learning per token on MINK-tokenized technical text (`token_budget_scaling.csv`), a fixed MI300X compute budget buys **~24% more training tokens** with PRAXIS than with GQA at $T=8192$ (or reaches equivalent validation loss earlier). However, **capacity saturation** at $N=313\text{M}$ eventually flattens the power-law curve regardless of architecture.

---

## 2. Controlled CPU Experiments (Observed Empirical Trends)

### A. Token Scaling: MINK-PRAXIS vs GQA (`d=48, ~104K total / ~80K body`, MINK-tokenized technical text)
Source: `experiments/results/token_budget_scaling.csv` (2-seed means, cosine LR):

| Tokens Seen | Tok / Body Param | GQA (`103.3K`) Val Loss | **PRAXIS (`104.9K`) Val Loss** | PRAXIS Gain |
|---:|---:|---:|---:|---:|
| 15,360 | `0.20×` | 9.0972 | **4.4017** | `-4.6955` |
| 30,720 | `0.39×` | 5.2407 | **3.7879** | `-1.4528` |
| 61,440 | `0.78×` | 3.9824 | **3.3423** | `-0.6401` |
| 102,400 | `1.30×` | 3.7093 | **3.1139** | `-0.5954` |
| 153,600 | `1.95×` | 3.5088 | **2.9468** | `-0.5620` |
| 230,400 | `2.93×` | 3.3846 | **2.7966** | `-0.5880` |
| 307,200 | `3.90×` | 3.3259 | **2.7469** | `-0.5790` |

**Trend:** PRAXIS at `61.4K` tokens (`3.342`) nearly matches GQA at `307.2K` tokens (`3.326`) — roughly a **5× sample-efficiency lead** in the early data-rich regime on MINK technical text.

### B. High-Ratio Overtraining & Curriculum (`body_params = 20,474`, infinite unique streaming LM)
Source: `experiments/results/token_budget_overtrain_curriculum.csv` (2-seed means):

| Tokens Seen | Tok / Body Param | Uniform Val Loss | Δ Loss per +10× Ratio | Curriculum (`easy→mixed→hard`) Val Loss |
|---:|---:|---:|---:|---:|
| 46,080 | `2.3×` | `2.6801` | — | `2.6509` |
| 115,200 | `5.6×` | `2.2680` | `-1.25 / 10×` | `2.3076` |
| 230,400 | `11.3×` | `2.0662` | `-0.35 / 10×` | `2.1413` |
| 384,000 | `18.8×` *(~Chinchilla)* | `1.9627` | `-0.14 / 10×` | `1.9949` |
| 576,000 | `28.1×` | `1.9094` | `-0.057 / 10×` | `1.9044` |
| 806,400 | `39.4×` | `1.8645` | `-0.040 / 10×` | `1.8081` (`s0: 1.709, s1: 1.907`) |
| 1,075,200 | `52.5×` | `1.8325` | `-0.024 / 10×` | `1.7732` (`s0: 1.656, s1: 1.891`) |

**Trends Observed:**
1. Diminishing returns are steep and measurable: moving `2.3× → 18.8×` improves loss by `-0.717` nats; moving `18.8× → 52.5×` (`2.8×` more tokens!) adds `-0.130` nats; the slope from `39.4× → 52.5×` slows to `-0.024` nats per `10×` tokens/param.
2. **Curriculum caveat:** Sharp difficulty transitions produced higher seed variance (`seed 0` reached `1.656`, `seed 1` stalled at `1.891`), indicating that real-corpus curricula should use **gradual mixture annealing** (e.g., replay of earlier domains) rather than abrupt phase cuts.

### C. Unique Tokens vs Excessive Repetition (`204,800` fixed training tokens, `104.9K` PRAXIS)
Source: `experiments/results/token_budget_repetition.csv` (2-seed means on MINK-tokenized text):

| Unique Pool Tokens | Effective Epochs | Mean Train Loss | **Mean Held-Out Val Loss** | Generalization Gap |
|---:|---:|---:|---:|---|
| 56,000 | `3.66` | `2.5006` | **`2.9394`** | Healthy |
| 25,000 | `8.19` | `1.3927` | **`4.0728`** (`+1.133`) | Severe memorization |
| 8,000 | `25.60` | `1.0598` | **`5.2833`** (`+2.344`) | Severe collapse |
| 2,500 | `81.92` | `0.1581` | **`6.5471`** (`+3.608`) | Catastrophic overfitting |

**Critical Lesson:** Training tokens are NOT interchangeable with unique tokens. Lowering train loss by repeating an insufficient corpus **actively destroys validation generalization**.

---

## 3. Candidate Token-Budget Evaluation (`3B` through `50B`)

Assumptions for estimates below: **MINK-PRAXIS 313M** (`313.25M` total / `264.10M` body), sequence length **$T=8192$** (`2.493 GFLOPs/tok` 3× fwd+bwd), **1× AMD MI300X** (`1.3 PFLOP/s` peak BF16). Hardware timings are **theoretical estimates** at `35%` (conservative un-fused) and `50%` (optimized fused) MFU. Note: `44.59 GB` currently acquired corpus $\approx 12$–$13.5\text{B}$ raw tokens (at `3.3`–`3.6 B/tok`), likely `~8`–$11\text{B}$ unique clean tokens after cross-source dedup & privacy quarantine (exact count `NOT_MEASURED`).

| Budget | Tok / Total | Tok / Body | Total FLOPs (3× @ 8K) | Est. MI300X Hrs (35% / 50% MFU) | Epochs on ~10B Unique Pool | Expected Behavior & Risk Profile |
|---|---:|---:|---:|---:|---:|---|
| **3B** | `9.6×` | `11.4×` | `0.0075 Z` | `4.6h / 3.2h` | `0.3×` | **Severe undertraining.** Insufficient for coding/agentic syntax & long-tail reasoning. |
| **6B** | `19.2×` | `22.7×` | `0.0150 Z` | `9.1h / 6.4h` | `0.6×` | **Chinchilla compute-optimal.** Cleanest loss-per-FLOP; undertrains deployment capabilities (especially multi-turn SWE/terminal reasoning). |
| **10B** | `31.9×` | `37.9×` | `0.0249 Z` | `15.2h / 10.7h` | `~1.0×` | **1-epoch fit to current acquired corpus (~10B clean est.).** Zero repetition penalty; strong baseline efficiency. |
| **15B** | `47.9×` | `56.8×` | `0.0374 Z` | `22.8h / 16.0h` | `~1.5×` | **Sweet-spot overtraining on current corpus.** Modest 1.5× weighting of top-quality verified trajectories/math; minimal overfitting risk. |
| **20B** | `63.8×` | `75.7×` | `0.0499 Z` | `30.5h / 21.3h` | `~2.0×` (or `1×` w/ expansion) | Strong compact-model regime (~76× body); safe up to ~2× epochs on clean technical data. |
| **30B** | `95.8×` | `113.6×` | `0.0748 Z` | **`45.7h / 32.0h`** | `~3.0×` on 10B (need >=15–20B unique!) | **Ambitious MINK target.** Achievable in <2 days on 1× MI300X, **but requires acquiring >=15–20B unique clean tokens** to keep epochs `<= 2×` and avoid repetition decay. |
| **40B** | `127.7×` | `151.5×` | `0.0997 Z` | `60.9h / 42.6h` | `~4.0×` on 10B (need >=20B unique) | Steep diminishing returns (`<0.02–0.03` nats/10× projected); high risk of wasting compute unless corpus scales to >=20–25B unique tokens. |
| **50B** | `159.6×` | `189.3×` | `0.1247 Z` | `76.1h / 53.3h` | `~5.0×` on 10B (need >=25B unique) | **Excessive overtraining risk** for 313M parameters without >=25–30B truly unique diverse tokens; capacity bottleneck dominates. |

---

## 4. Training & Data-Mixture Strategy Comparison

| Strategy | Assessment for MINK-PRAXIS 313M |
|---|---|
| **Unique-Token 1-Epoch** | Gold standard against memorization (`repetition.csv` confirms lowest val loss). Requires acquiring ~15–30B post-dedup unique tokens for 15B–30B runs. |
| **Multi-Epoch Repetition (Uniform)** | Safe up to ~2× on high-entropy code/text; degrades rapidly above ~4× (empirically shown: `8.2×` epochs jumped val loss `+1.13` nats). |
| **Quality-Weighted + Mixed-Epoch** | **Best practical strategy:** 1 epoch on broad deduplicated technical text + `2×`–`3×` upsampling ONLY on execution-verified trajectories (`reward=1.0`), math derivations, and clean docs. |
| **Smooth Curriculum / Context Annealing** | Start at $T=2048$/$4096$ with clean foundational code/math, anneal mixture smoothly toward long-context ($T=8192$) multi-turn SWE/terminal trajectories in final 30%–40% with continuous replay (avoids `task-264` phase-shock variance). |
| **Redundancy- & Difficulty-Aware Sampling** | Mandatory for MINK: `MINK_MASTER_DATASET_SELECTION.csv` already flagged `0.94`–`0.96` prefix near-duplication from shared system prompts (`SWE-agent`, `Nemotron-Terminal`). Strip/dedup boilerplate before epoch accounting! |

---

## 5. Structured Debate: Competing Budget Recommendations

### Case A — Strongest Argument for **6B Tokens**
- **Core thesis:** At `19.2×` total params (`22.7×` body), `6B` sits right on the Chinchilla compute-optimal frontier (`~6.4–9.1 hrs` on 1× MI300X). Every FLOP yields maximal validation-loss drop (`task-264` showed `2.3× → 18.8×` gave `-0.72` nats vs only `-0.13` nats for `18.8× → 52.5×`). With limited cloud credits and an unverified 44.6 GB corpus (`~10B` clean tokens), `6B` guarantees **zero repetition**, fast iteration across multiple ablations, and budget headroom to instead scale up to **MINK 500M** if 300M saturates.
- **Weakness:** Leaves massive capability on the table for a fixed 300M deployment footprint, especially on long-horizon coding/terminal tool chains that require many exposures per syntax/API pattern.

### Case B — Strongest Argument for **10B–15B Tokens**
- **Core thesis:** `10B–15B` (`32×–48×` total; `38×–57×` body) matches the **actual physics of MINK's current data inventory** (~`44.59 GB` acquired $\approx 8$–$12\text{B}$ unique clean tokens). At `15B` (`~16–23 hrs` on 1× MI300X), MINK-PRAXIS captures the steepest portion of overtraining gains with `<= 1.5×` effective epochs on curated high-reward subsets, avoiding repetition collapse while costing half the MI300X hours of `30B`.
- **Weakness:** If MINK ultimately aims to compete as a standalone compact coding agent, stopping at 15B when 30B only costs an extra ~16–23 MI300X hours could leave 3–5% downstream coding/math accuracy unrealized (assuming unique data is expanded).

### Case C — Strongest Argument for **20B–30B Tokens**
- **Core thesis:** Modern 300M–500M compact models are **inference-bound over their lifetime**, not training-compute-bound (`30B` on MINK-PRAXIS takes just **~32–46 hours on a single MI300X**!). Because MINK-PRAXIS cuts FLOPs by `19.3%` at $T=8192$ and demonstrates superior token efficiency in small-scale LM tests, `30B` tokens with PRAXIS costs roughly the same FLOPs as `24B` tokens with GQA (`0.0748 ZFLOPs` vs `0.0745 ZFLOPs` for 24B GQA!). **Condition:** Must acquire and deduplicate at least **15B–20B unique clean tokens** (expanding beyond the currently acquired 44.6 GB using the remaining cataloged datasets in `MINK_MASTER_DATASET_SELECTION.csv`) so average repetition stays `<= 1.5×–2.0×`.
- **Weakness:** Running `30B` on *only* the currently acquired ~10B unique pool (`3×` across the board) risks diminishing/negative returns on the lower-quality portion of the corpus, and `95.8×` total (`113.6×` body) pushes closer to 300M capacity saturation.

### Case D — Strongest Argument for **40B–50B Tokens**
- **Core thesis:** If training compute is virtually free and `>=30B–40B` truly unique high-quality tokens are assembled, pushing to `40B–50B` (`128×–160×`) squeezes the final few percent of factual/API memorization into 313M parameters without increasing inference latency.
- **Weakness (Decisive):** At `151×–189×` body parameters on a `264M`-body model, capacity saturation is severe (`task-264` slope already slowed to `-0.024` nats/10× by `52.5×`), MI300X wall-clock climbs to `43–76 hrs`, and MINK does **not** currently possess 30B–40B unique clean tokens on disk. Compute spent from `30B → 50B` (`~0.050 ZFLOPs`) is better invested in training a **500M MINK-PRAXIS model on 20B–25B tokens**!

---

## 6. Final Conditional Token-Budget Recommendation (for MINK-PRAXIS 313M)

These recommendations are **conditional on MINK-PRAXIS passing its 41M MI300X smoke test & pilot**:

| Tier | Recommended Budget | Ratio (`Total / Body`) | Est. MI300X Time ($T=8K$, 35%–50% MFU) | Minimum Unique Clean Corpus Required | When to Choose |
|---|---|---:|---:|---:|---|
| **1. Minimum Viable** | **6B tokens** | `19.2× / 22.7×` | `6.4 – 9.1 hrs` | `>= 6B` unique | Tight compute/time budget, initial end-to-end 313M sanity run, or baseline vs GQA-313M. |
| **2. Balanced (Corpus-Aligned)** | **15B tokens** *(or 12–15B)* | `47.9× / 56.8×` | `16.0 – 22.8 hrs` | `>= 10B` unique (fits current 44.6 GB post-dedup!) | **Best default if training on the currently acquired 44.6 GB corpus** after approvals A-01..A-10, keeping average repetition `<= 1.5×`. |
| **3. Ambitious (Full 30B Objective)** | **30B tokens** | `95.8× / 113.6×` | `32.0 – 45.7 hrs` | **`>= 15B–20B` unique** (`<= 2×` avg epochs) | **Recommended full target** *once* bulk acquisition from `MINK_MASTER_DATASET_SELECTION.csv` expands clean deduplicated tokens to `>=15B–20B`, using quality-weighted sampling + smooth context annealing. |
| **4. Optional Overtraining** | **40B tokens** *(cap at 40B; skip 50B)* | `127.7× / 151.5×` | `42.6 – 60.9 hrs` | `>= 25B` unique | Only if `>=25B` unique tokens exist AND `20B→30B` eval checkpoints still show strong coding/agentic slope. Otherwise, scale model size to `500M` instead of `50B` tokens. |

**Bottom Line:** MINK-PRAXIS makes the **30B-token objective ~19.3% cheaper in FLOPs at $T=8192$** (`~32–46 hrs` on 1× MI300X) and demonstrates superior early token efficiency on CPU. Do **not** blindly slash the 30B goal to 6B out of compute fear; instead, **gate 15B vs 30B on unique deduplicated corpus size (`>=10B` for 15B; `>=15–20B` for 30B)** so unique-token diversity matches the token budget.

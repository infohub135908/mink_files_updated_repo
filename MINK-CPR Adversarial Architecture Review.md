# MINK-CPR — Adversarial Architecture Review

**Subject:** MINK-CPR (Causal Predictive Refinement Network), Architecture Proposal v0.2
**Reviewing against:** MINK AI Project Specification v1.0
**Purpose of this document:** falsification, not endorsement. Every section is written to find the failure, and to state which failure is cheap to prove.
**Date:** 29 November 2026

---

## 0. Verdict before the argument

| Question | Verdict |
|---|---|
| Is MINK-CPR technically coherent? | Yes. The causality math is correct, the ablation list is right, the honesty is unusual. |
| Is the novelty defensible? | No. It is a fixed-pair, detail-preserving lifting pyramid with a token-level synthesis readout. WAT already does the tree reduction; the detail stream is the only real differentiator and it is probably inert. |
| Will it train efficiently on one MI300X? | Only at large batch and long sequence. At the 2K–8K pilot settings it will be launch-bound. |
| Will it reach the stated capability target? | No — and the architecture is not the reason. The 6B-token, 300M-parameter plan is roughly two orders of magnitude short of the data and 5–10x short of the model size needed to drive Claude Code or Codex. |
| Should the 300M run happen? | No. |
| Should a cheap falsification experiment happen? | Yes — one week, ~$20 of GPU time, 30M parameters. |

The single most important sentence in this review: **the project is optimizing a 1.2x lever (sequence mixer) while leaving 10–50x levers (data volume, distillation, model size) untouched, and it has bounded the model so tightly that no architecture can meet the stated goal.**

---

## 1. Restating the objective, correctly

The stated goal is "maximum efficiency: train on large token counts for a small parameter model, as fast as possible, keeping as much intelligence from the tokens as possible."

That sentence conflates four independent quantities. They have very different leverage:

| Quantity | What controls it | Credible size of the effect |
|---|---|---|
| FLOPs per token at long context | Sequence mixer (attention vs. linear) | 3–10x at 32K+, ~1x at 2K |
| **Capability per training token** | **Data quality, curriculum, distillation, objective** | **5–50x** |
| Capability per parameter | Model size, depth/width, training tokens per parameter | 2–10x |
| Wall-clock per token | Kernel efficiency, arithmetic intensity, occupancy | 0.3–3x |

MINK-CPR is a bet on row 1 and, through the detail stream, a hoped-for contribution to row 2. But architecture almost never moves row 2 much. The best measured result in this space is H-Net, which gets roughly 1.2–1.6x data efficiency on code from a much more aggressive idea — learned content-dependent chunking — and even that is a modest multiplier ([H-Net, arXiv:2507.07955](https://arxiv.org/html/2507.07955)). Meanwhile SmolLM2-360M was trained on 4 trillion tokens ([SmolLM2, arXiv:2502.02737](https://arxiv.org/html/2502.02737)); Qwen3-Next used 15T. MINK's plan is 6B.

So the honest framing of the trade is: **MINK-CPR might buy 3–8x lower FLOPs at 32K+ context, in exchange for giving up the one operation that agentic coding depends on — exact content-addressed retrieval — while the project's real deficit is a factor of 500 in training tokens.** That is not a good trade. Any review that does not say this first is flattering the proposal.

---

## 2. Mathematical audit

### 2.1 Defect D1 — the coarse stream has capacity \(r\), not \(d\), and it is the only long-range channel

This is the central flaw and everything else follows from it.

The update is \(c_i = a_i + U_\ell(d_i)\) with \(U_\ell\) low-rank of rank \(r\). Therefore \(c_i \in a_i + \mathrm{Im}(U_\ell)\), and \(\mathrm{Im}(U_\ell)\) is an \(r\)-dimensional subspace of \(\mathbb{R}^d\). The coarse vector is, structurally, **one token's hidden state plus at most \(r\) dimensions of anything else.**

Unrolling the recursion, the level-\(L\) vector is approximately

\[
c^{(L)} \;\approx\; x_{t_0} \;+\; \sum_{k=1}^{L} U_k\!\left(d^{(k)}\right)
\]

where \(x_{t_0}\) is a single original token's representation and every correction is rank-\(r\). Two consequences:

1. **The long-range representation is dominated by one token.** A level-10 vector standing for 1024 tokens is essentially "the hidden state of the token 1024 positions back, perturbed." That is not a summary. It is a passthrough with a footnote.
2. **Capacity is at most \(d\), and realistically far less.** 1024 tokens compressed into 1024 floats is ~1 float per token, before any learning, with no orthogonalization between successive adds. A transformer represents the same span with \(1024 \times 1024\) floats. The design imposes a ~1000x compression by construction, and then has no mechanism to decide which 1000:1 to keep.

Compare this to what already exists. A Mamba-2 head carries a state of size \(d_{\text{state}} \times d_{\text{head}}\) per head, with **input-dependent** write, decay, and read. Gated DeltaNet carries a per-head matrix state updated by an error-correcting delta rule with data-dependent forgetting ([Gated Delta Networks, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html)).

MINK-CPR's long-range path is **strictly weaker than Mamba-2's**: no selectivity, no gate, no decay, no keys, and then an additional \(2^L{:}1\) spatial pooling on top. The proposal inherits every recall limitation of state-space models and adds new ones. Section 5.4 of the proposal claims "bounded ring buffers" as a virtue; the cost of that boundedness is paid here.

### 2.2 Defect D2 — the detail stream is very likely inert

The proposal's differentiator is \(d_i = b_i - p_i\), retained per level. Ask what \(d_i\) actually contains.

\(p_i = P_\ell(a_i, q_i)\) predicts the hidden state of the next token (level 1) from the current token's hidden state. Adjacent token hidden states in a trained LM are close to conditionally independent given the prefix; predicting \(b\) from \(a\) is close to predicting noise. So \(\|d_i\| \approx \|b_i\|\), and \(d_i\) is essentially a linear re-encoding of \(b_i\).

But \(b_i = H[2i+1]\) is the hidden state of a token that is already inside the causal window and already reachable by the local stencil at lags \(\{1,2,4,8,16\}\). So level-1 detail adds **no information the local path does not already have.** At higher levels, \(d^{(\ell)}\) is the residual of predicting a pooled vector, and synthesis only reads the most recent one — again redundant with what the coarser level just delivered.

Prediction: an ablation removing the detail stream entirely shows no significant loss, and may show a small gain from the freed capacity. The proposal lists this as ablation #1 and says the detail stream is one of the four most important experiments. That instinct is correct; the expected answer is that it does not matter.

This matters because the detail stream **is** the novelty claim. Remove it and MINK-CPR is a fixed-stride binary lifting pyramid with a synthesis readout — i.e., a variant of [Wave-Attractor-Tree](https://arxiv.org/abs/2603.00812), which already reports \(O(n)\) merge operations, \(O(\log n)\) parallel depth, and \(O(nd^2)\) total work using recursive GLU merges to replace attention.

### 2.3 Defect D3 — there is no content addressing, so there are no induction heads

Every operation in MINK-CPR is either (a) a fixed-offset stencil or (b) a fixed pairwise pooling. Neither can express "find the earlier position whose key matches the current query and copy its value." That operation is what attention provides, and it is what induction heads implement.

This is not a soft concern. It is proven: two attention layers can copy strings of length exponential in model size, while any fixed-state model cannot copy beyond its state size ([Jelassi et al., ICML 2024](https://arxiv.org/html/2402.01032)). Empirically, pretrained transformers dramatically outperform matched state-space models at copying and retrieval even when the SSMs have lower perplexity — the exact failure signature MINK-CPR risks.

Agentic coding is a copying task. Every turn involves reproducing an identifier, a file path, an API signature, a compiler error string, or a diff hunk exactly. A model that is good at average perplexity and bad at copying will look acceptable on validation loss and be unusable in a harness. The proposal's own stop condition #2 anticipates this; it should be treated as the default outcome, not the tail risk.

Recent hybrid evidence reinforces the point rather than softening it. Qwen3-Next keeps full attention in one layer out of four specifically because no finite-state memory reproduces exact token-level retrieval, and reports that the 3:1 hybrid beats either monolithic choice ([Qwen](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list&asuniq=a9bbfc50), [Raschka, hybrid attention gallery](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)). Industry's answer to this exact problem was not "remove attention," it was "keep some attention."

Small controlled runs show how sharp the cliff is: in a 4-layer width-64 comparison, at 32 key-value pairs softmax attention recalled 100%, DeltaNet 36%, linear attention 26%, Gated DeltaNet 2% ([hybrid attention analysis](https://blog.korolevalab.com/blog/2026/hybrid-attention/)). Extrapolate that curve downward for a design with less capacity per level than Gated DeltaNet and you get the predicted failure.

### 2.4 Defect D4 — the write is ungated, so the memory saturates

\(c = a + U(d)\) has no forget gate, no decay, no write-strength, and no key. It is a fixed additive accumulation. This is precisely the family of update rules that S4 → Mamba → Mamba-2 → Gated DeltaNet → Gated DeltaNet-2 spent four years replacing, for one reason: **ungated additive state saturates.** New information cannot displace old information, so the state becomes an average of everything and therefore a summary of nothing.

The proposal's §5.2 discusses weight sharing across scales but never asks whether the update rule should be a delta rule rather than an addition. That is the largest single omission in the mathematics. The delta rule is literally "predict the value, write the prediction error" — MINK-CPR's conceptual premise — and it is already the state of the art in linear attention when combined with gating ([Gated DeltaNet-2, 2026](https://arxiv.org/html/2605.22791v1)).

The irony is worth stating plainly in the debate: **ChatGPT's key idea already exists, is already proven, and is already deployed — just in the temporal-memory axis instead of the spatial-pooling axis. MINK-CPR moves a winning idea to the axis where it has no published support.**

### 2.5 Defect D5 — gradient descent will find the no-op solution

Early in training, \(P_\ell\) and \(U_\ell\) carry almost no signal: they cannot predict \(b\) from \(a\) better than a constant, so their gradients are small relative to the local path and the readout. The path of least resistance for the optimizer is

\[
P_\ell \to \text{const}, \qquad U_\ell \to 0, \qquad G^c_\ell, G^d_\ell \to \text{small}
\]

at which point \(c_i = a_i\), the pyramid passes the first element of each pair upward unchanged, the detail streams carry pure noise, and the synthesis term contributes nothing. **The model collapses to a dilated causal convolution with a straight-through identity across 11 levels — a known-weak architecture — while still paying full parameter and compute cost for the pyramid.**

Weight sharing across levels makes this worse, not better: a shared \(U\) receiving near-zero gradients from all 11 levels stays near zero. The proposal lists "shared weights cause negative transfer" as a risk (#6); the real risk is not negative transfer but **shared collapse**.

There is no mechanism in the design that forces the pyramid to be useful: no auxiliary multiscale loss (§8.2 explicitly excludes auxiliary losses from v1), no bottleneck pressure, no skip-gate initialization trick. This is the most likely empirical outcome and the cheapest one to detect. A 30M run with the detail/coarse paths instrumented for norm will show within a few hundred million tokens whether the pyramid is alive.

### 2.6 Defect D6 — the completion clock is correct, but the receptive-field arithmetic is not

The clock itself checks out. A group at level \(\ell\) indexed \(j\) covers tokens \([j2^\ell, (j+1)2^\ell - 1]\); it is complete when \((j+1)2^\ell - 1 \le t\), giving \(j_{\max} = \lfloor (t+1)/2^\ell \rfloor - 1\). Correct, and the pseudocode's warning against clamped gathers is the right instinct.

But §3.5 claims "a starting configuration of 10–11 levels and maximum lag 16 is intended to cover roughly 16K–32K token-scale history." That is a **path-length** claim, not a **capacity** claim, and the proposal half-admits it ("this must be measured... not assumed," "a design target, not a guarantee of useful recall"). It should be stated more strongly: **receptive field is the wrong metric.** D1 shows the channel carrying that field has capacity bounded by \(d\), filtered through 11 successive rank-\(r\) writes and 11 successive averages. A pathological but valid way to say it: a single scalar has infinite receptive field and conveys one bit.

Also note the quiet cost of strict causality: each level's freshest information lags by up to \(2^\ell - 1\) tokens. At 11 levels that is up to 2047 tokens of staleness at the top. So the model's **freshest** long-range context is nearly two thousand tokens old, and its **freshest** short-range context comes from the local stencil. There is a growing dead zone between roughly 64 and 2048 tokens where nothing fresh is available at any scale. Nobody has measured whether that band carries useful signal in code; it probably does — that is the band containing the function being defined and the struct being edited.

### 2.7 Defect D7 — fixed even/odd pairing is a bad prior for code

Tokens are not a stationary signal. A fixed pair boundary cuts at an arbitrary position that has nothing to do with syntactic or semantic structure. Two problems:

1. **Half the pairs straddle a natural boundary** (end of identifier / start of operator), which is exactly the pair the predictor cannot predict and the detail stream must carry in full — wasted capacity.
2. **Parity artifacts.** The model can learn position-dependent behavior from pairing phase, which is a leaky form of absolute position information that will not survive to sequences of different alignment. Testable, and the proposal correctly lists it.

H-Net's entire contribution is that boundaries should be learned and content-dependent, and its measured gains are largest on code — precisely because code has strong but irregular structure ([H-Net](https://arxiv.org/html/2507.07955)). Adopting fixed pairing throws that away for no benefit other than implementation simplicity.

---

## 3. Complexity and implementation audit

### 3.1 The FLOP argument is real, and larger than the proposal claims

Worth crediting precisely, because it is the proposal's strongest card. With \(d = 1024\), one transformer block costs

\[
\underbrace{12\,T d^2}_{\text{projections+MLP}} \;+\; \underbrace{4\,T^2 d}_{\text{attention}}
\]

The attention term overtakes the linear term at \(T \approx 3d \approx 3{,}072\) tokens. At 32K tokens, attention is roughly 90% of the block's FLOPs. A MINK-CPR block of comparable width costs approximately \(20\text{–}25\,T d^2\) with no \(T^2\) term, so at 32K it is roughly **5–8x cheaper in FLOPs**, and the ratio keeps improving with context.

So the proposal undersells its own case. It should not be dismissed on FLOPs.

### 3.2 But wall-clock is not FLOPs, and at pilot scale this design is launch-bound

The critical flaw in the implementation plan is arithmetic intensity. MINK-CPR's operations are elementwise subtractions, strided gathers, and rank-\(r\) matmuls on tensors that shrink by half at every level. At \(T = 2048\) and 11 levels, the top level holds **one or two vectors**. A kernel over \(1 \times 1024\) elements is pure launch overhead.

Count the launches: 26 blocks × 11 levels × ~8 fused ops ≈ 2,300 launches per forward; roughly 6,000 per training step including backward. On ROCm, realistic overhead for a small kernel is 10–20 µs. That is **60–120 ms of pure overhead per microstep**.

Compare against actual compute. A 300M model at batch 16 × 2,048 tokens = 33K tokens needs \(6 \times 3\times10^8 \times 3.3\times10^4 \approx 6\times10^{13}\) FLOPs; at a realistic 300–400 TFLOP/s effective on MI300X that is ~170 ms. So overhead is 35–70% — tolerable. But at the planned pilot setting (batch 4, 2K, 30M model), compute drops to ~15 ms against the same ~90 ms of overhead: **6x slowdown, and the throughput-scales-linearly-with-T experiment in Stage B will measure launch overhead, not architecture.**

This is the experiment that will produce a misleading negative result and cause a good idea to be killed, or a bad idea to be excused. Fusion must precede the throughput claim, and the proposal's ordering (profile → fuse) is right but its Stage B pilot precedes it.

### 3.3 Memory: training is fine, inference is genuinely excellent

Training activation memory is not a blocker on a 192 GB device. The pyramid retains ~2T vectors per block (details + coarse levels), so ~52·T·d values across 26 blocks: at T=4096, d=1024, bf16, that is ~440 MB per sample, ~14 GB at batch 32. Fine — but it does cap batch size at roughly half what a transformer of the same width would allow, which costs throughput.

Inference is where MINK-CPR wins cleanly, and this deserves more emphasis than the proposal gives it:

| Context | 300M transformer KV cache (26 layers, MHA, bf16) | MINK-CPR bounded state |
|---|---:|---:|
| 8K | 0.9 GB | ~9 MB |
| 32K | 3.5 GB | ~9 MB |
| 128K | 14 GB | ~9 MB |

Decode cost is also flat per token. For the actual deployment target — a local model inside Claude Code or Codex on a workstation or a single GPU — this is a real, defensible advantage, and it is the argument the proposal should lead with. The problem is that it buys constant memory by capping recall, and the harness truncates context anyway.

### 3.4 ROCm-specific risks the proposal does not name

- Strided gathers on `even`/`odd` slices produce non-contiguous tensors; ROCm's compiler handles these worse than CUDA's, and each unfused gather is a separate memory pass.
- Very small kernels at levels 8–11 will simply not saturate a 304-CU device. On MI300X the wavefront is 64 lanes; a tensor with 1,024 elements occupies 16 wavefronts — one compute unit's worth, out of 304.
- Tolerance for BF16 in repeated additive accumulation across 11 levels is untested. Accumulated addition of 11 terms of similar magnitude loses ~3–4 bits of mantissa; the proposal's "BF16 after numerical validation" is the right hedge, but the pyramid is exactly the structure where this will bite, and the mitigation (FP32 accumulation of the coarse chain) costs the memory bandwidth the design was trying to save.

---

## 4. Novelty audit

The proposal's prior-art survey is unusually good and the "novelty boundary" section is honest. Two things it missed, and one thing it overstates.

| Prior art | Overlap with MINK-CPR | Assessment |
|---|---|---|
| Classical lifting scheme (even/odd split, predict, update) | The entire cell | Admitted. The cell is not new. |
| [Wave-Attractor-Tree, arXiv:2603.00812](https://arxiv.org/abs/2603.00812) | Binary tree reduction replacing attention, \(O(n)\) merges, \(O(\log n)\) depth, GLU merge ops | **Closer than the proposal admits.** Same asymptotic profile, same topology, same purpose. MINK-CPR differs by keeping residuals and adding a per-token readout. |
| [H-Net, arXiv:2507.07955](https://arxiv.org/html/2507.07955) | Multi-scale hierarchy with learned chunking, encoder/bottleneck/decoder, strong code results | The dominant competitor. It has everything MINK-CPR has except the detail stream, plus learned boundaries and a real sequence mixer at coarse scale. |
| [Byte Latent Transformer, ACL 2025](https://aclanthology.org/2025.acl-long.453.pdf) | Local encoder → global latent model → local decoder; entropy-driven patching | The same local/global/local shape, at 2 levels, with a transformer in the middle. Strong evidence the **shape** works when the middle is attention. |
| DeltaNet / [Gated DeltaNet, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html) / [GDN-2, 2026](https://arxiv.org/html/2605.22791v1) | "Predict the value, write the residual" as a memory update | **Missed by the proposal, and it is the deepest overlap.** The conceptual core is the delta rule. |
| [Jelassi et al., ICML 2024](https://arxiv.org/html/2402.01032) | Proof that fixed-state models cannot copy long spans | Missed. Directly bounds what MINK-CPR can be expected to do. |
| Selective SSM / Mamba-2, Mamba-3 | Gated, content-dependent state | [Mamba-3](https://arxiv.org/abs/2603.15569) is cited; the **reason** it exists (§: richer recurrence, complex state for state tracking) is not internalized. |

**Conclusion on novelty.** The defensible claim is a narrow one: "a lifting-style pyramid whose residuals are retained and re-read at token resolution, with a strict autoregressive availability clock." That is a real but small delta over WAT + BLT + lifting. It is a workshop-paper contribution, not an architecture that justifies a from-scratch 300M training run before it has beaten a transformer at 30M parameters.

The proposal already says this ("may prove worse than a well-implemented Mamba... must earn adoption through compute-matched experiments"). The debate does not need to relitigate honesty. It needs to press the point that **the interesting part of the design — the residuals — is the part most likely to be dead weight, and the boring part — the pyramid — is the part already published twice.**

---

## 5. Project-level audit: where this actually fails

This section has nothing to do with architecture and is more decisive than everything above.

### 5.1 The token budget is off by two orders of magnitude

| Model | Parameters | Training tokens | Tokens/param |
|---|---:|---:|---:|
| MINK 300M | 300M | 6B | 20 |
| SmolLM2-360M | 360M | 4,000B | ~11,000 |
| Chinchilla-optimal reference | 300M | 6B | 20 |

MINK's plan is exactly Chinchilla-optimal, which is the **minimum** for a usable model and the wrong target for something that must run cheaply at inference. SmolLM2-360M uses **667x** more tokens. Even granting that curated technical data is denser per token (generously, 2–3x), MINK is short by two orders of magnitude.

Now the constructive part, because this is fixable. On one MI300X:

\[
\text{compute} = 6 \times 3\times10^{8} \times N_{\text{tok}}
\]

| Token budget | FLOPs | GPU-hours @ 400 TFLOP/s | Cost @ $1.99/hr |
|---|---:|---:|---:|
| 6B (planned) | 1.1e19 | 7.5 h | $15 |
| 20B | 3.6e19 | 25 h | $50 |
| 60B | 1.1e20 | 75 h | $150 |
| 200B | 3.6e20 | 250 h | $500 |

**The $100 credit is not the binding constraint. A 300M model can afford ~60B tokens in about three days for under $200.** The binding constraint is that nobody can hand-curate 60B unique tokens of high-quality technical data alone, and repetition beyond ~4 epochs degrades (the proposal cites this correctly). So the realistic ceiling is more like 20–30B unique × 3–4 epochs ≈ 60–100B effective. That is a 10–15x improvement on the plan for ~$150, and it should be the revised target regardless of which architecture wins.

### 5.2 A 300M model cannot drive Claude Code or Codex

This is the finding that most changes the project, and it is measurable from published deployment guidance rather than from first principles.

Concrete constraints from people actually running local models in these harnesses:

- **Context floor.** The harness system prompt plus tool schemas is large. Guidance converges on 25–32K as the minimum for Claude Code and 64K+ for Codex; at 8K the system prompt and tool definitions consume the window before any of the user's code arrives ([local harness setup notes](https://gist.github.com/renezander030/39249215616a095d74fe6c66b0348641), [Codex local provider setup](https://vdf.ai/blog/codex-local-llm-setup/)). The proposal's Stage C plan starts at 2K and grows to 8K. **That is below the floor at every stage.** Its own 10–11 level design yields 16–32K nominal — exactly at the minimum, with zero headroom for a repo file.
- **Tool-call reliability.** Sub-7B models emit malformed tool calls regardless of harness; the cliff is reported around 4B and below ([local model analysis](https://dev.to/rudratosh/can-a-local-llm-replace-claude-code-the-benchmark-everyone-quotes-is-the-wrong-one-2kna)). A 300M model is roughly 13x below the cliff.
- **Error compounding.** At 99% per-call validity, a 10-call chain succeeds 90% of the time; at 97%, 74%. Long agent sessions are 50+ calls. A model that is marginally worse per call is unusable over a session, and this is multiplicative — a 5% per-call deficit becomes a 10x session failure rate.
- **Measured scaling.** Sub-1B models are significantly worse than 1–3B at agentic function calling; 1–3B reached ~66% overall accuracy in a controlled study ([TinyLLM, arXiv:2511.22138](https://arxiv.org/html/2511.22138)).

There is a genuine counterexample: a 350M model fine-tuned specifically on tool-use data reached 77.55% pass rate on ToolBench versus 26% for a much larger model with chain-of-thought prompting. So a sub-1B model **can** do narrow, well-specified tool calling. But "narrow single-step API selection" is not "multi-file refactor with test-driven iteration in a 64K window," and the claim does not transfer.

**Implication:** the architecture project and the product goal are misaligned. Even a perfect MINK-CPR at 300M fails the product requirement. Either the product target moves to 1–3B (which changes the FLOP calculus but not the conclusion at 32K+, since the crossover scales with \(d\)), or the product is out of reach.

### 5.3 The 27-domain corpus and 6B tokens are mutually impossible

27 primary domains, 12 languages, plus HTML/CSS, at 6B tokens, is ~220M tokens per domain, or ~30M tokens per language. That is a documentation-sized corpus, not a competence-sized one. The project specification's corpus ambition, evaluation ambition, and token budget are three different projects.

### 5.4 The "100% random initialization" constraint contradicts the efficiency goal

The specification forbids pretrained weights (§3.2, §8.1). This is defensible for provenance and independence. It is indefensible as an efficiency strategy.

Distillation into a 300M–1B student from a strong coder teacher is the single highest-leverage technique available for "maximum capability per parameter per token," worth an order of magnitude more than any sequence-mixer change. Every competitive small model in 2026 is distilled to some degree. By ruling it out for philosophical reasons, the project commits to paying full price for capability it could license for free.

This should be surfaced explicitly in the debate as a decision, not an oversight: **you may have provenance or you may have efficiency, but the proposal claims both while only being able to deliver one.**

### 5.5 The staging plan cannot answer the question it asks

Stage A→B→C→D goes 30M → 300M. That ladder answers "does the architecture work at scale," which is the wrong question, and skips the question that matters: **does it beat a transformer at 30M?** If it loses at 30M, 300M will not save it — architecture rankings are stable across a 10x parameter range, and the proposal's own stop conditions imply it knows this.

The 30M experiment is cheap enough that it should not be a stage. It should be a gate, run in week one, before any AMD procurement conversation.

---

## 6. The strongest case against my own critique

Fairness requires stating what would prove this review wrong, and there is a real version of it.

The case for MINK-CPR is not "it will match a transformer on recall." It is: **for this specific deployment — a local model inside a harness, running on one machine, most tokens being long file contents and tool output — constant-memory decode with 5–8x lower FLOPs at 32K+ may be worth more than exact recall, because the harness supplies the context fresh every turn and compacts it when it overflows.**

Under that framing:
- The recap problem is mitigated by the harness re-sending file content rather than relying on model memory.
- The local path plus a 2048-token window covers most edit-local decisions.
- The compute savings fund 10x more training tokens, which is the term that actually matters.
- And a 1–2B version of this architecture running at 3–5x the throughput of a comparable transformer on a single box is a genuinely differentiated product.

That argument has a real chance of being correct for a **serving** objective. It fails for a **capability** objective, and the specification asks for capability.

A second steelman: the detail stream could be made to work if the predictor is strong. If \(P_\ell\) were a 2-layer stencil network with a wide bottleneck rather than a rank-\(r\) projection, \(d_i\) would be genuinely low-entropy and the pyramid would carry real information. The proposal specifies "small learned bottleneck functions," which is the wrong choice for exactly this reason. This is fixable, and it is the best single change available (see R2).

---

## 7. If they insist: eight specific redesigns

Ordered by expected value. Each one targets a named defect.

**R1 — Gate the write (fixes D4).** Replace \(c = a + U(d)\) with

\[
c = \sigma(g)\,\odot\,a \;+\; \big(1 - \sigma(g)\big)\,\odot\, U(d), \qquad g = W_g[a; d]
\]

per-channel, content-dependent. This alone converts an additive accumulator into a learnable memory and is the difference between "saturates" and "selects."

**R2 — Fatten the predictor (fixes D2).** Give \(P_\ell\) a wide bottleneck (e.g. \(4r\)) and make \(U\) low-rank-plus-diagonal rather than pure low-rank. The detail stream only carries information if the predictor is strong enough to leave something behind. Without this, D2 is fatal.

**R3 — Widen the read (fixes D1).** Synthesis currently reads one vector per level. Read the last \(k\) vectors per level (\(k = 4\text{–}8\)) with learned weights, or attach a small per-level slot memory with content-based selection. This raises per-level capacity from \(r\) to \(k \cdot d\) and is the cheapest possible fix for the capacity ceiling.

**R4 — Learn the boundaries (fixes D7).** Replace fixed even/odd pairing with H-Net-style similarity-based chunking, or at minimum with byte-class-aware boundaries. Code's structure is irregular; fixed parity is the worst possible prior.

**R5 — Keep a few attention layers (fixes D3).** The evidence is overwhelming that some full attention is required for exact retrieval. Put a gated-attention block every 8th layer, or every 4th if budget allows. This is the entire industry answer (Qwen 3:1, Kimi Linear, Jamba, Hymba) and it costs maybe 15% of the FLOP advantage while recovering most of the capability.

**R6 — Add multi-token prediction (serves the actual goal).** Predict 2–4 future tokens per position. Measured gains in data efficiency and gradient signal per token, plus free speculative decoding. The proposal omits it entirely; for a small model trained on many tokens this is one of the highest-ROI additions available, and it directly serves "keep as much intelligence from the tokens as possible."

**R7 — Instrument the pyramid, do not just ablate it.** Log \(\|U(d)\|/\|a\|\) and \(\|G^d(d)\|/\|z\|\) per level every 100 steps. If the ratios decay toward zero you have found D5 and can stop within an hour of compute instead of after a 300M run.

**R8 — Raise the token budget 10x and the size target 3x.** 60–100B tokens, and plan for 1B rather than 300M if the product target is unchanged. Both are affordable; neither is being done.

Note what R1–R6 do collectively: they turn MINK-CPR into a hybrid GDN/attention model with a hierarchical front-end and MTP. That is not a coincidence. **The redesign path converges on the architecture the field already converged on**, which is itself the strongest argument in this review.

---

## 8. The cheapest experiments that could kill it

Each row is one claim, one test, one falsification criterion. Total cost of rows 1–4 is under $30 and about four days.

| # | Claim under test | Experiment | Kill criterion | Cost |
|---|---|---|---|---|
| 1 | The pyramid learns something | 30M params, 2B tokens, log \(\|U(d)\|/\|a\|\) per level | Ratio decays < 0.05 by 500M tokens | $10 |
| 2 | Detail streams matter | Same run ± detail stream | No loss difference AND equal recall | $5 |
| 3 | It beats a transformer | 30M, 2B tokens, vs. matched transformer and matched Mamba-2 | Any loss or recall deficit > 5% | $5 |
| 4 | Causality is airtight | Future-token perturbation at every position, all 11 levels | Any logit change | $0 |
| 5 | It scales | 30M vs 60M vs 120M, compare loss-per-FLOP slope | Slope worse than transformer's | $30 |
| 6 | Recall survives | Copy / associative recall suite at 2K, 8K, 32K | Copy accuracy below 90% at 8K | $5 |
| 7 | It is fast in practice | Fused kernels, measure tok/s at 2K/8K/32K vs transformer | Worse than 1.5x transformer at 8K | $0 |

Row 3 is the one to run first. If a 30M MINK-CPR does not beat a 30M transformer at equal tokens and equal FLOPs, nothing about 300M will change that, and the AMD procurement conversation should not happen.

---

## 9. Risk register, ranked by severity × likelihood

| # | Risk | Severity | Likelihood | Detection cost |
|---|---|---|---|---|
| 1 | 300M model cannot drive the target harness (context floor + tool reliability) | Fatal | Near-certain | $0 (already known) |
| 2 | Token budget too small for competence by ~500x | Fatal | Certain | $0 |
| 3 | Pyramid collapses to no-op identity | Fatal to the idea | High | $10 |
| 4 | Exact recall fails; unusable on real code tasks | Fatal to the idea | High | $5 |
| 5 | Detail stream inert; novelty evaporates | Fatal to novelty | High | $5 |
| 6 | Launch-bound at pilot scale; misleading throughput | Severe | High | $0 |
| 7 | Fixed pairing creates parity artifacts | Moderate | Medium | $0 |
| 8 | BF16 accumulation instability across 11 levels | Moderate | Medium | $0 |
| 9 | ROCm gather/fusion immaturity | Moderate | Medium | $0 |
| 10 | Shared weights cause collapse not negative transfer | Severe | Medium | $10 |

Note that the three fatal risks are all detectable for under $30, and two of them require no compute at all.

---

## 10. The alternative design

If the goal is genuinely "small model, many tokens, in a harness, on one GPU," the defensible choice in late 2026 is not a novel architecture. It is:

**Recommended: a 3:1 Gated DeltaNet / gated-attention hybrid with MTP.**

| Component | Choice | Why |
|---|---|---|
| Token mixer | 75% Gated DeltaNet, 25% gated softmax attention | Measured to beat either monolithic option; 4x lower KV cache; keeps exact retrieval in the attention layers ([Qwen](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list&asuniq=a9bbfc50), [Raschka](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)) |
| Memory update | Gated delta rule (error-correcting, decay) | The proven version of MINK-CPR's core idea |
| Output objective | MTP-2 or MTP-4 | Free data efficiency + speculative decode |
| Front-end (optional) | Byte-level local encoder with learned chunking | H-Net's measured 1.2–1.6x on code, only if the simpler model underfits |
| Width/depth | d=1024, 24–28 layers at 300M; d=2048, 32 at 1B | Deep-and-thin wins below 1B |
| Vocab | 64K, tied embeddings | Code needs identifier coverage |
| Initialization | Distill from a strong coder teacher if provenance permits | 10x capability per dollar |
| Reference implementations | `flash-linear-attention`, `mamba`, `transformers` | Runs on ROCm today; no custom kernels needed for v1 |

Expected outcome: matches or beats a same-size transformer on quality, cuts long-context decode memory ~4x, and needs no architecture research to justify. Then, and only then, test whether a hierarchical residual front-end adds anything on top — as a single ablation on a working model, not as a from-scratch bet.

The honest comparison for the debate: MINK-CPR offers a possible 5–8x FLOP reduction at 32K with unproven capability. The hybrid offers a measured 4x memory reduction at 32K with **proven** capability, using open kernels, on hardware that already runs them. For a project with one GPU and a $100 credit, the second is not the conservative choice. It is the only choice that reaches the goal.

---

## 11. Where ChatGPT will push back, and the answer

The proposal's §15 already lists 14 questions it wants challenged. These are the five arguments it will make in response to this review, and the specific rebuttal.

**"It's linear in T, attention is quadratic, so it wins at long context."**
True on FLOPs, and conceded at 5–8x. Irrelevant to the failure. The design's constraint is not speed, it is that it cannot copy. You cannot buy back a copying failure with throughput. Also: at the 2K–8K settings actually planned for the pilot, attention is 40–75% of FLOPs and the design is launch-bound, so the advantage does not exist where it will be measured.

**"The detail stream recovers the information the coarse path loses."**
Only if the predictor is strong enough to produce low-entropy residuals. The spec gives it a rank-\(r\) bottleneck, which guarantees near-identity residuals, which are then redundant with the local stencil. And synthesis reads only the newest detail per level, so old details never reach the readout anyway. The detail stream is a second copy of the input at 2x the memory, not a recovery mechanism.

**"Bounded state is fine because bounded state is all Mamba has, and Mamba works."**
Mamba works at 1.5B+ on natural language with 10T+ tokens and still loses to transformers on copying ([Jelassi](https://arxiv.org/html/2402.01032)). MINK-CPR has **less** capacity per level than Mamba-2 (no selectivity, no gate, plus 2^L:1 pooling). And the baseline the proposal must beat is not Mamba, it is Mamba-3 or Gated DeltaNet, which Mamba-3's own paper names as the strongest prior model ([Mamba-3](https://arxiv.org/abs/2603.15569)). The proposal's baseline list omits Gated DeltaNet entirely. That omission should be corrected before any comparison is claimed.

**"We'll ablate it, so the process is sound."**
The ablation process is sound and the ordering is wrong. Twenty-six 20M–50M ablations is a ten-week program that produces a well-documented negative result. The right process is one 30M run against one transformer baseline, in week one, and the ablation grid only if that run survives. Ablations are for choosing between live options, not for resurrecting dead ones.

**"Novel architectures are how you get an edge; copying the frontier gets you nothing."**
You do not get an edge from a sequence mixer. You get an edge from data, distillation, and post-training on agent traces. The frontier converged on hybrids after paying for the research; re-deriving that research with one GPU and a $100 credit is a decade of work funded at 1/10,000th the cost. The edge available here is a **specialized** small model with excellent tool-use training, not a new token mixer.

---

## 12. Final recommendation

**Split the project. They are currently one project and should be two.**

**Bet A — Architecture research (small, fast, falsifiable).** One week, one 30M model, one transformer baseline, ~$30. Question: does the pyramid do anything? Publish or discard. Do not procure AMD hardware for this. Do not run the ablation grid until row 3 of §8 passes.

**Bet B — Product (the thing that can actually ship).** A 1–2B hybrid GDN/attention model with MTP, trained on 60–200B tokens, fine-tuned on tool-use and agent traces, which can hold a 64K window and emit reliable tool calls in Claude Code and Codex. This is achievable on the available compute for a few hundred dollars. It is the only path that satisfies the specification's capability criteria.

**If Bet A succeeds**, port the winning token mixer into Bet B as one component. That is the entire value of Bet A — a component, not a replacement.

**Do not run the 300M MINK-CPR training run.** Not because the architecture is bad — it may be interesting — but because at 300M with 6B tokens and an 8K context ceiling, it cannot produce a model that does the job, so the run answers no question anyone is asking.

The proposal's closing line is right and should be taken literally: "If it cannot win on measured quality per accelerator-hour, it should be rejected rather than defended because the design sounds original." The measurement to run is thirty million parameters, two billion tokens, and one afternoon.

---

## Sources

- Hwang et al., Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net), ICLR 2026 — [arXiv:2507.07955](https://arxiv.org/html/2507.07955)
- Mamba-3, Improved Sequence Modeling using State Space Principles, ICLR 2026 — [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Wave-Attractor-Tree: A Hierarchical Binary Tree Reduction Architecture for Efficient Sequence Modeling — [arXiv:2603.00812](https://arxiv.org/abs/2603.00812)
- Yang, Kautz, Hatamizadeh, Gated Delta Networks: Improving Mamba2 with Delta Rule, ICLR 2025 — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html)
- Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention, 2026 — [arXiv:2605.22791](https://arxiv.org/html/2605.22791v1)
- Pagnoni et al., Byte Latent Transformer: Patches Scale Better Than Tokens, ACL 2025 — [ACL Anthology](https://aclanthology.org/2025.acl-long.453.pdf)
- Jelassi, Brandfonbrener, Kakade, Malach, Repeat After Me: Transformers are Better than State Space Models at Copying, ICML 2024 — [arXiv:2402.01032](https://arxiv.org/html/2402.01032)
- Allal et al., SmolLM2: When Smol Goes Big, 2025 — [arXiv:2502.02737](https://arxiv.org/html/2502.02737)
- TinyLLM: Evaluation and Optimization of Small Language Models for Agentic Tasks on Edge Devices, 2025 — [arXiv:2511.22138](https://arxiv.org/html/2511.22138)
- Qwen, Qwen3-Next: hybrid Gated DeltaNet + gated attention — [Qwen blog](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list&asuniq=a9bbfc50)
- Raschka, Hybrid Attention — LLM Architecture Gallery — [sebastianraschka.com](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)
- Hybrid attention: why new LLMs keep full attention in only a few layers — [korolevalab](https://blog.korolevalab.com/blog/2026/hybrid-attention/)
- vLLM, Claude Code integration — [docs.vllm.ai](https://docs.vllm.ai/en/stable/serving/integrations/claude_code/)
- Codex Local LLM Setup: Ollama, LM Studio, llama.cpp and vLLM — [vdf.ai](https://vdf.ai/blog/codex-local-llm-setup/)
- Claude Code with local LLMs and ANTHROPIC_BASE_URL — [setup notes](https://gist.github.com/renezander030/39249215616a095d74fe6c66b0348641)
- Can a local LLM replace Claude Code? — [dev.to](https://dev.to/rudratosh/can-a-local-llm-replace-claude-code-the-benchmark-everyone-quotes-is-the-wrong-one-2kna)
- AMD Instinct MI300X specifications — [amd.com](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)

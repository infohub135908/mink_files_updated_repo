# MINK AI — Architecture Proposal v0.2

## MINK-CPR: Causal Predictive Refinement Network

**Status:** Research proposal; not yet implemented or validated  
**Purpose:** A compact autoregressive language model for technical intelligence  
**Target sizes:** 300M, 500M, and 750M parameters  
**Initial training accelerator:** One AMD Instinct MI300X, subject to access and credit approval  
**Training origin:** 100% random initialization  
**Architecture family:** Non-attention, multirate, causal predictive-residual network  

> **Critical qualification:** MINK-CPR is a newly specified candidate architecture for MINK AI, not a claim that every mathematical component is unprecedented. Multiresolution sequence models, wavelet-inspired convolution, hierarchical chunking, and prefix-scan sequence models already exist. The intended contribution is the complete causal predictive-refinement design described here. A literature search cannot prove global novelty; that requires a more exhaustive academic and patent review.

---

# 1. Executive proposal

MINK-CPR is built around a simple premise:

**Do not spend the same amount of computation repeatedly comparing every token with every previous token. Keep nearby detail at high resolution, transform older context into progressively slower representations, and preserve the prediction error created at each compression step.**

The model represents a sequence through a hierarchy of increasingly coarse streams. At each level it:

1. Takes two consecutive representations.
2. Uses the first representation and a causal summary of earlier representations to predict the second.
3. Stores the difference between the actual second representation and its prediction as a *detail* vector.
4. Uses that detail to correct the first representation into a lower-rate *coarse* vector.
5. Passes only the coarse stream to the next level, while retaining the detail stream for later refinement.

The process repeats across multiple temporal scales. A top-down synthesis path then combines the latest causally available coarse and detail information with a short, high-resolution local path to predict the next token.

This is not a Transformer with a different attention operator. The network contains no token-to-token attention, no Q/K/V projections, no attention softmax, and no quadratic attention matrix. Nor is it a conventional state-space model whose entire history is represented by one recurrent state. Its core computation is a hierarchy of causal predictive splits, residual detail streams, and coarse-scale processing.

## What this architecture is trying to optimize

| Objective | Design response |
|---|---|
| Small parameter count | Share the main predictor/update weights across temporal scales; use bottleneck projections |
| Large training-token budget | Avoid quadratic attention and keep the per-token processing cost approximately linear in sequence length |
| Long context | Increase the temporal span represented by each higher level |
| Exact recent syntax and identifiers | Keep a high-resolution local path and recent detail buffers |
| Parallel training | Use fixed pairwise operations, causal finite-lag stencils, and vectorized tensor operations |
| Low-memory inference | Keep bounded ring buffers at each scale rather than a full key/value history |
| Technical code and security work | Preserve short-range ordering, punctuation, operators, identifiers, paths, and assembly-level details |
| AMD execution | Prefer dense, fused, predictable operations that can be benchmarked and optimized on ROCm |

The design is an engineering hypothesis. It may prove worse than a well-implemented Mamba, RWKV, Hyena, or compact Transformer at the target scale. It must earn adoption through compute-matched experiments.

---

# 2. Research landscape and prior-art audit

The non-Transformer language-model field is already substantial. MINK should not pretend it is starting in an empty design space.

## 2.1 Major neighboring families

| Research family | Established idea | Relevance to MINK-CPR | Important distinction |
|---|---|---|---|
| Transformer | Content-based token-to-token attention | Quality and recall baseline | MINK-CPR removes pairwise token attention entirely |
| Mamba / Mamba-2 / Mamba-3 | Selective state-space processing, parallel training algorithms, compact recurrent inference state | Strong linear-time baseline | MINK-CPR uses multirate residual streams rather than one recurrent state representation |
| RWKV-7 | Expressive state evolution with parallelizable training and constant-size recurrent inference state | Strong compact-model baseline | MINK-CPR does not use the RWKV generalized delta-rule recurrence |
| Hyena | Long implicit convolutions and data-controlled gating | Long-context, attention-free baseline | MINK-CPR uses explicit pairwise predictive decomposition rather than long implicit filters as its central operation |
| Multiresolution Convolutional Memory | Wavelet-motivated multiscale causal convolution | Direct conceptual neighbor | MINK-CPR's central representation is a predict-then-correct detail/coarse split, not only a dilated convolution tree |
| MegaByte / MBLM | Hierarchical modeling of byte or patch sequences | Demonstrates the value of multi-rate processing | MINK-CPR does not rely on a local Transformer/Mamba submodel plus a separate global model |
| H-Net | Learned, content-dependent chunking and hierarchical sequence processing | Important direct competitor, particularly for code | MINK-CPR uses fixed causal pair reduction and preserves prediction residuals instead of learning chunk boundaries |
| Prefix-Scannable Models (PSMs) | Generalized prefix-scan framework for parallel training and compact sequential evaluation | Warns against claiming prefix/tree computation as novel | MINK-CPR is not based on a general prefix-scan aggregation operator |
| Wave-Attractor-Tree (WAT) | Hierarchical binary tree reduction for sequence modeling | Close conceptual neighbor; preprint, not established evidence of superiority | MINK-CPR uses causal predict/correct residual streams and a separate per-token synthesis path |
| Titans / hierarchical memory models | Learned long-term memory and segment-level memory processing | Relevant to long-context information retention | MINK-CPR's base proposal has no learned external memory module |

## 2.2 Specific findings that shape this proposal

- **Mamba** showed that input-dependent state-space updates and a hardware-aware training algorithm can make a linear-time model effective on language. Its own paper identifies content-dependent propagation and forgetting as important for discrete sequence data. MINK must therefore be compared against a real selective-state-space model, not merely against a slow unoptimized Transformer.
- **Mamba-2** connected structured state-space models and attention through state-space duality and reported a 2–8× faster core than the earlier Mamba formulation in its tested setting. This reinforces that a theoretically different architecture is not automatically a faster implementation.
- **Mamba-3** (2026) further explores richer recurrences, complex-valued state updates, and multi-input/multi-output state processing, including retrieval and state-tracking evaluations. It is a contemporary comparator, not an outdated baseline.
- **RWKV-7** reports constant-memory inference and parallelizable training, with published models from 0.19B to 2.9B parameters. It is especially relevant because MINK is also targeting compact model sizes.
- **Hyena** demonstrated that long implicit convolutions and gating can model very long contexts without dense attention. It is an important alternative if MINK-CPR's multirate kernels are not efficient.
- **Sequence Modeling with Multiresolution Convolutional Memory** already used a wavelet-motivated multiresolution causal convolution tree. Therefore, neither multiresolution nor causal convolution can be claimed as new by itself.
- **MegaByte** and **Multiscale Byte Language Models** show that multi-rate sequence processing can support very long byte sequences. MINK's tokenizer decision should be judged against this literature, especially for code and technical text.
- **H-Net**, accepted at ICLR 2026, shows compute- and data-matched improvements from learned hierarchical chunking, with particularly strong reported results for code and sequences without simple segmentation cues. This makes H-Net one of the most important comparison points for MINK.
- **Prefix-Scannable Models**, also at ICLR 2026, formalize a broad class of models whose state aggregation can be evaluated through prefix-scan-style algorithms. The binary tree or prefix-scan idea is therefore not a defensible novelty claim.
- **Wave-Attractor-Tree** (arXiv preprint, 2026) also proposes hierarchical binary-tree sequence reduction. It is a direct conceptual neighbor, but its claims should be treated as preliminary until independently reproduced.

### Novelty boundary

The MINK proposal's candidate differentiators are the *combination and causal use* of:

1. A predict-the-second-half / correct-the-first-half pair transform.
2. Explicit retention of prediction-error detail streams at each scale.
3. A strictly causal completion clock that determines when each scale becomes available to a token prediction.
4. Weight-shared low-rank processing across levels.
5. A bounded high-resolution recent-history path combined with multiscale coarse context.
6. A top-down per-token synthesis path that reads all completed scales without attention.

This is a proposed language-model architecture built from established mathematical ideas, not a claim to have invented split/predict/update. The classical lifting scheme explicitly uses an even/odd split, prediction residual, and update; wavelet methods use this structure for multiresolution decomposition and perfect reconstruction. MINK-CPR's proposed difference is the strict autoregressive completion clock, the way scale-conditioned causal prediction is composed across levels, and the token-level synthesis path. H-Net, lifting-wavelet methods, multiresolution convolution, and other hierarchical sequence models are close enough that an external reviewer may still classify MINK-CPR as a variant of known hierarchical predictive coding. That criticism must be taken seriously.

---

# 3. Core design: Causal Predictive Refinement

## 3.1 Representation levels

Let the input sequence contain `T` token positions. Let `H^0` be the full-resolution hidden sequence after token embedding and a small local causal processing step.

At level `ℓ`, each element represents a temporal span of approximately `2^ℓ` original tokens:

- Level 0: one vector per token.
- Level 1: one vector per two tokens.
- Level 2: one vector per four tokens.
- Level 3: one vector per eight tokens.
- Level 4: one vector per sixteen tokens.
- And so on.

The coarse sequence becomes progressively shorter. The high-frequency detail vectors from each level remain available to the synthesis path.

## 3.2 The Predictive Split-Update Cell

To construct level `ℓ` from level `ℓ-1`, pair adjacent vectors from `H^(ℓ-1)`:

- `a_i = H^(ℓ-1)[2i]`: the first vector in the pair.
- `b_i = H^(ℓ-1)[2i+1]`: the second vector in the pair.
- `q_i`: a causal context vector computed from `a_i` and earlier vectors in `H^(ℓ-1)`. It must never use `b_i` or any future position.

The predictor estimates the second vector:

```text
p_i = P_ℓ(a_i, q_i)
```

The detail stream stores the prediction error:

```text
d_i = b_i - p_i
```

The coarse update incorporates the observed detail into the first vector:

```text
c_i = a_i + U_ℓ(d_i)
```

The next level receives the coarse sequence:

```text
C^ℓ[i] = c_i
H^ℓ[i] = C^ℓ[i]
```

The resulting `C^ℓ` and `d^ℓ` each represent a group of `2^ℓ` original tokens. The detail stream is retained; the coarse stream is fed to the next level.

**Mathematical precedent:** this split/predict/update arrangement is structurally related to the classical wavelet *lifting scheme*. In lifting, a signal is split into even and odd samples, the odd samples are predicted from the even samples, and the prediction residual is used to update the coarse/even branch. The general operation is therefore not claimed as new. MINK's design hypothesis is the strict language-model causality schedule, learned scale-shared neural operators, and multi-scale autoregressive synthesis built around it.

`P_ℓ` and `U_ℓ` are small learned bottleneck functions. The predictor uses a causal finite-lag stencil at the current scale. The update is a low-rank transformation of the detail vector. The design does not need to make the compression lossy by throwing the detail away: the fine-scale difference is retained and can be reused when forming token-level representations.

### Why predict the second half?

The model asks: given the first half of a local pair and the already observed past, how much of the second half can be predicted? The predictable part is represented in the coarse path; the residual is represented explicitly in the detail path.

The architecture does not assume that details are noise. In source code, a single punctuation mark, operator, register name, API identifier, path, or constant may carry critical meaning. The detail stream exists precisely because information that looks locally unusual must not be discarded by aggressive compression.

## 3.3 Causal timing: no future leakage

A coarse or detail vector is available only after every original token in its group has been observed.

For zero-indexed token position `t`, the latest completed group at level `ℓ` is:

```text
j_ℓ(t) = floor((t + 1) / 2^ℓ) - 1
```

If `j_ℓ(t) < 0`, no complete group exists at that scale yet. Otherwise the token prediction at position `t` may use only the detail and coarse vectors indexed at or before `j_ℓ(t)`.

Examples:

| Current observed position `t` | Level 1: groups of 2 | Level 2: groups of 4 | Level 3: groups of 8 |
|---:|---:|---:|---:|
| 0 | none | none | none |
| 1 | group 0 | none | none |
| 2 | group 0 | none | none |
| 3 | group 1 | group 0 | none |
| 7 | group 3 | group 1 | group 0 |
| 8 | group 3 | group 1 | group 0 |

This availability rule is central. A model that accidentally feeds a completed pair summary to the prediction of the second token inside that pair would leak the target token and invalidate the training result.

### Reference forward-pass pseudocode

The reference implementation should use explicit shifts and slices before any kernel fusion:

```python
h = token_embeddings                         # [batch, T, d]
details = []
coarse_levels = []

for level in range(1, num_levels + 1):
    # Causal stencil is evaluated at even positions only.
    even = h[:, 0::2, :]
    odd  = h[:, 1::2, :]
    context = causal_stencil(h)[:, 0::2, :]

    predicted_odd = predictor(even, context, scale_id=level)
    detail = odd - predicted_odd
    coarse = even + updater(detail, scale_id=level)

    details.append(detail)
    coarse_levels.append(coarse)
    h = coarse

# For each token t, gather only completed groups using
# j_level(t) = floor((t + 1) / 2**level) - 1.
# Negative indices are masked, never clamped into a future group.
# Fuse the available local, detail, and coarse representations.
logits = tied_vocab_head(causal_multiscale_synthesis(...))
```

The pseudocode is intentionally simple. A production implementation must handle odd sequence lengths, padding, the final unpaired vector at each level, packed sequences, and the first-token boundary explicitly. It must not use an ordinary clamped gather for unavailable groups, because that can silently select an invalid value.

## 3.4 The high-resolution local path

The local path protects the information most easily damaged by compression:

- neighboring token order;
- whitespace and indentation;
- punctuation and operators;
- identifier fragments;
- stack and register names;
- short source-code constructs;
- command-line flags;
- paths and version strings.

It uses a short causal stencil and channel transformations. Initial stencil offsets to test are:

```text
{0, 1, 2, 4, 8, 16}
```

These are offsets in the current scale's sequence, not necessarily original token offsets. At higher levels, each offset covers a larger section of the original sequence.

The local path is not intended to remember an entire document. It provides reliable short-range detail while the pyramid carries larger-scale context.

## 3.5 Coarse-scale context

Each level's predictor uses a small causal stencil over the current scale. A useful starting set of lags is:

```text
{1, 2, 4, 8, 16}
```

At level `ℓ`, those lags correspond to increasingly long spans in the original sequence, because each vector at that level represents `2^ℓ` original tokens. Through the hierarchy, the effective context grows exponentially with the number of levels while the number of vectors processed at higher levels shrinks geometrically.

For `L` levels and maximum stencil lag `K`, a rough upper-bound receptive-field estimate is on the order of `K × 2^L` to `2K × 2^L`, depending on how the local paths are composed. This must be measured from the actual computational graph rather than assumed from the formula.

A starting configuration of 10–11 levels and maximum lag 16 is intended to cover roughly 16K–32K token-scale history. This is a design target, not a guarantee of useful recall over that full span.

## 3.6 Top-down synthesis

At each original token position `t`, the model gathers the latest causally available coarse and detail vectors from each level:

```text
z_t = W_local h_t
      + Σ_ℓ [ G^c_ℓ(c^ℓ[j_ℓ(t)]) + G^d_ℓ(d^ℓ[j_ℓ(t)]) ]
```

where:

- `h_t` is the current high-resolution token representation;
- `c^ℓ` is the coarse stream at level `ℓ`;
- `d^ℓ` is the detail stream at level `ℓ`;
- `G^c` and `G^d` are learned projection/gating functions;
- unavailable levels contribute zero.

The gathered representation passes through a channel refinement function and a normalization step before the vocabulary projection.

The detail stream and coarse stream are not treated as two independent models. Together they form one representation at multiple resolutions. In an implementation, the projections should be shared across levels where practical, with small learned scale embeddings or scale gates for specialization.

## 3.7 Full network block

A MINK-CPR block contains five operations:

1. **Local feature transform:** updates each token's channels without comparing it against all previous tokens.
2. **Causal predictive pyramid:** recursively creates coarse and detail streams using the Predictive Split-Update Cell.
3. **Scale processing:** applies small scale-conditioned channel transforms to the reduced sequences.
4. **Top-down synthesis:** brings the available multi-scale context back to token-level positions using the causal completion rule.
5. **Channel refinement:** transforms the synthesized representation and passes it to the next MINK-CPR block.

The entire model is a stack of these blocks with residual connections. The token embedding and output vocabulary matrix should initially be tied to reduce parameter count.

```mermaid
flowchart TD
    A[Token IDs] --> B[Token embedding]
    B --> C[High-resolution causal local path]
    C --> D[Pair split at level 1]
    D --> E[Predict second half from first half + past]
    E --> F[Detail residual D1]
    F --> G[Update coarse stream C1]
    G --> H[Repeat pair split / predict / update at levels 2...L]
    H --> I[Top coarse-scale causal processing]
    I --> J[Top-down synthesis with completed detail and coarse streams]
    C --> J
    F --> J
    J --> K[Channel refinement]
    K --> L[Tied vocabulary projection]
    L --> M[Next-token probabilities]
```

The diagram is a conceptual dataflow, not a finalized layer graph. The final implementation should keep all branches strictly causal and use the same completion-index rule for every scale.

---

# 4. What MINK-CPR deliberately does not use

The proposed baseline contains:

- no multi-head self-attention;
- no Q/K/V attention projections;
- no token-wise softmax over previous positions;
- no quadratic attention matrix;
- no Transformer encoder or decoder blocks;
- no conventional key/value cache;
- no MoE router in the first version;
- no external retrieval database inside the base neural architecture;
- no Mamba or RWKV recurrence as its central sequence-mixing operator;
- no learned dynamic chunk-boundary router in the first version.

This is deliberate. The first implementation must test the predictive-refinement principle without confounding it with many unrelated mechanisms.

---

# 5. Complexity and efficiency hypothesis

## 5.1 Sequence-length cost

At level `ℓ`, the sequence has approximately `T / 2^ℓ` vectors and therefore approximately `T / 2^ℓ` pairs to process. Summing pair cells across levels gives:

```text
T/2 + T/4 + T/8 + ... < T
```

If one predictor and one update use a low-rank bottleneck of width `r`, their main multiply-add cost per pair is proportional to `5dr` for the predictor/update forms defined above. The pyramid's total predictive/update work is therefore proportional to `Tdr`, up to a constant factor. The local path and channel-refinement layers add their own `O(Td²)` or low-rank costs. One pyramid pass therefore scales linearly with sequence length `T`; it is not constant-cost in width or depth.

If each of `B` network blocks performs a pyramid pass, the rough total is:

```text
O(B × T × channel_cost)
```

The proposal does not claim constant FLOPs per token independent of model width. Dense channel transforms still cost approximately `O(d²)` or the corresponding bottleneck cost. The key claim being tested is that temporal work grows approximately linearly with `T`, rather than quadratically.

## 5.2 Parameter sharing across scales

The predictor and update functions should initially share their main matrices across pyramid levels. Each level receives a small learned scale embedding or a small number of scale-specific gates.

Why:

- fewer unique weights;
- less optimizer-state memory;
- fewer parameters required to represent long context;
- more data can update the same core transformation at different temporal scales.

Risks:

- the same transformation may not be optimal at token scale and paragraph scale;
- gradients from different levels may conflict;
- scale-specific functions may ultimately be necessary.

A mandatory ablation compares fully shared, partially shared, and fully unshared level weights.

## 5.3 Training parallelism

During teacher-forced training, every pair operation at a level can be computed in parallel across sequence positions. Each level is then a shorter tensor sequence. The causal stencil is implemented with shifted tensors or fused causal kernels. There is no requirement to run one Python step per token or to materialize a pairwise token attention matrix.

The implementation should batch the work at each scale and fuse:

- pair gathering;
- predictor bottleneck projection;
- detail subtraction;
- update projection;
- coarse output;
- causal scale fusion.

Small-scale levels can underutilize a GPU if launched as many separate tiny kernels. Kernel fusion and batching across samples are therefore essential.

## 5.4 Streaming inference memory

For autoregressive inference, each scale needs only a fixed number of recent vectors for its causal stencil, plus the current partial pair. A ring buffer at each scale is enough for the proposed finite-lag context mechanism. Since level 1 updates once per two tokens, level 2 once per four tokens, and so on, the average number of pair-cell updates per new input token approaches `1 + 1/2 + 1/4 + ... < 2` per pyramid block, excluding local and synthesis work.

For `L` levels, stencil width `K`, and hidden width `d`, the core cached representation is approximately:

```text
O(K × L × d)
```

plus small per-level partial-pair and synthesis buffers. This is bounded for a fixed number of levels. Its context horizon grows by adding levels, not by storing every prior token.

Important limitation: bounded state is not the same as perfect arbitrary recall. Old exact strings may be compressed into coarse representations. MINK must separately benchmark long-distance identifier, number, and code-snippet recall.

## 5.5 Why asymptotic complexity is not enough

A theoretically linear architecture can still be slower than an optimized attention implementation because of:

- extra memory reads and writes;
- small, poorly occupied kernels;
- gather/scatter overhead;
- non-contiguous tensors;
- launch overhead;
- low arithmetic intensity;
- precision conversions;
- backward-pass memory pressure.

The implementation must report measured tokens/second, peak memory, optimizer throughput, and validation loss per accelerator-hour. No speedup should be claimed before benchmarking on the actual MI300X environment.

---

# 6. Initial model family and parameter budget

The target family remains:

| Model | Parameter target | Initial use |
|---|---:|---|
| MINK-300M | ~300 million | First serious training and architecture validation |
| MINK-500M | ~500 million | Wider/deeper scaling if 300M demonstrates good efficiency |
| MINK-750M | ~750 million | Largest planned version if additional compute is justified |

## 6.1 Provisional width/depth search points

These are starting points for a parameter-counting script, not finalized configurations:

| Variant | Candidate hidden width | Candidate CPR blocks | Vocabulary assumption |
|---|---:|---:|---:|
| 300M | 1,024 | 26 | 48K, tied input/output embeddings |
| 500M | 1,280 | 29 | 48K, tied input/output embeddings |
| 750M | 1,536 | 31 | 48K, tied input/output embeddings |

The parameter estimates depend on the exact predictor rank, channel-refinement width, and synthesis projections. These values must be recalculated by an executable model before training. The exact target is the total trainable parameter count, not the rough width/depth row.

## 6.2 Parameter accounting requirements

The implementation must report separate counts for:

- token embeddings;
- predictor matrices;
- update matrices;
- local feature transforms;
- scale-specific parameters;
- top-down synthesis projections;
- channel refinement layers;
- normalization and biases;
- vocabulary projection.

All weight tying must be verified in code. A configuration must not be called “300M” based on approximate hidden-size arithmetic alone.

---

# 7. Tokenization and technical text representation

MINK's corpus includes programming languages, Assembly, HTML/CSS, shell commands, technical documentation, cybersecurity material, mathematics, and scientific computing.

The initial tokenizer proposal is:

- a 48K subword vocabulary;
- byte fallback so any source byte or unusual symbol can be represented;
- explicit preservation of whitespace and newlines;
- careful treatment of indentation, tabs, punctuation, braces, operators, escape sequences, paths, version strings, and binary/hexadecimal literals;
- no aggressive normalization that changes code semantics.

This is a provisional choice. H-Net, MegaByte, and MBLM provide reasons to test byte-level or hierarchical alternatives, especially for code and unusual symbol sequences. Tokenizer and architecture must be evaluated jointly because tokenization changes the sequence length that the model must process.

Required tokenization tests:

1. exact round-trip of source files;
2. no whitespace loss;
3. exact round-trip of Assembly snippets;
4. exact round-trip of HTML/CSS and shell scripts;
5. low fragmentation of common technical identifiers;
6. robust handling of rare Unicode and malformed input;
7. no silent deletion or normalization of security-sensitive strings.

---

# 8. Training procedure

## 8.1 Training from random initialization

MINK-CPR is trained from 100% random initialization. No pretrained model weights are used. All embedding, predictor, update, channel transformation, and output weights are learned during MINK training.

## 8.2 Primary objective

The base training objective is standard autoregressive next-token cross-entropy:

```text
L_next = - Σ_t log P(x[t+1] | x[0:t])
```

The causal completion rule must be enforced in all scales. No detail/coarse vector containing token `x[t+1]` may enter the representation used to predict that token.

Auxiliary multiscale prediction losses should not be introduced in the first minimal implementation. First determine whether the architecture can learn with next-token loss alone. Auxiliary losses can be ablated later.

## 8.3 Training stages

**Stage A — unit tests and causality**

- Build a small random-weight model.
- Verify pair indexing at every level.
- Verify the completion clock for all sequence positions.
- Use a future-token perturbation test: changing tokens after `t` must not change logits at `t`.
- Verify gradients and finite loss.
- Verify exact tokenizer round-trips.

**Stage B — tiny architecture pilots**

- Train a 20M–50M parameter prototype.
- Use short sequences first.
- Profile every block and every scale.
- Confirm that throughput scales close to linearly with sequence length over the tested range.
- Run ablations with one, two, four, and several scale levels.

**Stage C — 300M pilot**

- Start at 2K context.
- Increase to 4K and 8K only when the current stage is stable and profitable.
- Compare training throughput, validation loss, code performance, recall, and memory against baselines.
- Use checkpoints and a fixed validation set.

**Stage D — 300M full run**

- Proceed only if the small pilots beat or justify the architecture's complexity.
- Initial planning point: approximately 6B training tokens, subject to validation curves and compute budget.

**Stage E — 500M and 750M**

- Scale only after the 300M model has a credible compute-efficiency result.
- Historical planning points are approximately 10B tokens for 500M and 15B for 750M. These are budget hypotheses, not guaranteed optimal token counts.

**Stage F — longer training experiments**

- Extend training only while held-out loss and downstream evaluations continue to improve enough to justify the cost.
- Do not assume that 100B tokens is automatically useful for a 300M–750M model.
- Test unique-data coverage, deduplication, controlled repeats, and data-mixture changes separately.

## 8.4 Scaling-law caution

Chinchilla's compute-optimal analysis made model size and training-token count a coupled optimization problem. Later work has shown that when inference cost is important, smaller models trained for much longer can be worthwhile, with one study examining very high token-to-parameter ratios. Data-constrained experiments also show diminishing value from repeated data: up to four epochs had negligible loss differences to unique data in the studied setting, while further repetition eventually reduced the value of additional compute.

These findings do not provide a universal token budget for MINK. They justify measuring loss and downstream capability against total compute rather than relying on one fixed tokens-per-parameter rule.

---

# 9. AMD MI300X training plan

## 9.1 Target hardware

The intended first accelerator is one AMD Instinct MI300X, subject to the user's access request and cloud-credit approval.

AMD lists the MI300X with:

- 192 GB HBM3 memory;
- 5.3 TB/s peak memory bandwidth;
- 1.3 PFLOPs peak BF16 performance (AMD's non-sparse figure).

These specifications make it a substantial single-GPU environment for 300M–750M experiments. They do not guarantee any particular training throughput, and they do not guarantee that the MINK implementation will be efficient without kernel tuning.

## 9.2 Software stack

Initial software plan:

- Linux environment supplied by the cloud provider;
- ROCm-supported PyTorch build;
- BF16 mixed-precision training after numerical validation;
- FP32 optimizer states/master parameters as appropriate;
- fused optimizer and normalization operations where reliable;
- Triton/Gluon or custom ROCm kernels only after a correct PyTorch reference implementation exists;
- automatic checkpointing to persistent storage.

AMD's current Primus documentation includes MI300X pretraining configurations using BF16 and directs users to current ROCm PyTorch training images. The documentation is useful as an environment reference; it does not mean the custom MINK-CPR blocks are already implemented or optimized there.

## 9.3 Kernel priorities

Prioritize these operations for fusion:

1. pair gathering and even/odd split;
2. predictor bottleneck projection;
3. detail subtraction;
4. update projection and coarse write;
5. scale-specific normalization/gating;
6. causal local stencil;
7. top-down detail/coarse fusion;
8. residual add and normalization.

Avoid optimizing all kernels at once. First measure where time is spent. The highest priority is reducing repeated memory traffic and kernel launches, not writing custom kernels for operations that are already fast enough.

## 9.4 Single-GPU training strategy

Because the initial target is one GPU, avoid model-parallel complexity in the first implementation. Use:

- a batch size and sequence length selected from actual peak-memory measurements;
- gradient accumulation when a larger effective batch is required;
- activation checkpointing if it improves throughput/memory tradeoffs;
- asynchronous dataset prefetching;
- pinned host-memory staging where beneficial;
- frequent resumable checkpoints;
- validation runs that do not disrupt the training process.

A 192 GB device does not remove the need to measure activation memory, optimizer state, and batch-size limits.

---

# 10. Data and corpus assumptions

Architecture efficiency cannot compensate for low-quality, duplicated, or legally unusable data.

The training corpus should be organized around MINK's domain taxonomy, with quality and licensing tracked at the source level. Priorities include:

- programming and source-code repositories;
- operating-system and terminal documentation;
- computer-science textbooks and learning material with compatible licenses;
- cybersecurity references and authorized lab material;
- software engineering and repository maintenance examples;
- computational mathematics;
- scientific computing material, including biology, physics, and chemistry only where computational methods, simulations, modeling, data analysis, or scientific software are involved;
- technical English and professional documentation;
- examples of debugging, failure diagnosis, recovery, and complete technical workflows.

Required governance:

- license/provenance ledger;
- source-level quality rating;
- exact deduplication;
- near-duplicate detection;
- secret and credential filtering;
- PII minimization;
- malware samples isolated from executable training pipelines;
- benchmark contamination checks;
- train/validation/test separation;
- reproducible token counting with the final tokenizer.

---

# 11. Evaluation plan: tests that can reject the architecture

MINK-CPR must be tested against the strongest realistic baselines that fit the same compute budget.

## 11.1 Mandatory baselines

At minimum compare:

1. A compact, well-implemented causal Transformer.
2. Mamba-2 or Mamba-3 at a matched parameter and compute scale.
3. RWKV-7 at a comparable parameter scale, where a reproducible training setup is available.
4. Optionally Hyena or another linear-time convolutional baseline.
5. H-Net or a comparable hierarchical chunking baseline if its implementation and compute setup can be reproduced fairly.

Do not compare against deliberately weak or unoptimized baselines.

## 11.2 Fair comparison rules

All models must use:

- the same tokenizer;
- the same training corpus and data order;
- the same train/validation split;
- the same parameter-count accounting convention;
- the same number of training tokens for token-matched comparisons;
- the same accelerator and numerical precision where possible;
- the same total training FLOP or accelerator-time budget for compute-matched comparisons;
- the same evaluation harness and decoding settings.

Report both token-matched and compute-matched results. A model that consumes more FLOPs per token should not be declared more efficient because it achieves lower loss after more compute.

## 11.3 Core language-model metrics

- validation cross-entropy;
- perplexity where meaningful;
- loss versus training tokens;
- loss versus total estimated FLOPs;
- tokens per second;
- training seconds per million tokens;
- peak accelerator memory;
- optimizer throughput;
- inference tokens per second;
- time-to-first-token;
- memory per generated token;
- checkpoint size and recovery time.

## 11.4 Technical capability evaluations

**Programming**
- code completion;
- syntax repair;
- debugging;
- unit-test generation;
- algorithm implementation;
- cross-language translation;
- repository-level code understanding.

**Low-level and security work**
- Assembly explanation and transformation;
- memory-layout and calling-convention reasoning;
- vulnerability root-cause analysis;
- secure-code review;
- controlled exploit-lab analysis;
- command-line and system administration tasks;
- defensive investigation and remediation.

**Long-context and recall**
- exact identifier recall;
- number and path recall;
- copy-span retrieval;
- key-value associative recall;
- state tracking;
- long-range code dependency tracking;
- multi-file repository questions.

**Scientific and mathematical reasoning**
- symbolic and numerical exercises;
- algorithm derivation;
- computational mathematics;
- reading scientific code and interpreting computational methods;
- reproducibility and data-analysis tasks.

**Execution reliability**
- multi-step task completion;
- interruption and resume;
- rollback correctness;
- tool-use planning;
- error recovery;
- consistency across long workflows.

## 11.5 Synthetic tests designed to expose weaknesses

- **Copy test:** Can the model reproduce an arbitrary identifier or token span seen earlier?
- **Associative recall:** Can it retrieve a value associated with a key introduced earlier?
- **State tracking:** Can it follow changing variables and environment state?
- **Order sensitivity:** Does reversing two earlier statements change the answer when it should?
- **Long-range dependency:** Can it follow an opening declaration to a distant use?
- **Boundary test:** Does performance change substantially with even/odd token position or pair alignment?
- **Context extension:** Does performance degrade smoothly as context length exceeds training length?
- **Rare symbol test:** Can it handle unusual Assembly mnemonics, operators, path strings, or punctuation sequences?

These tests matter because a model can have good average perplexity while failing exact retrieval or long-range program reasoning.

---

# 12. Required ablation program

Do not train the 300M full model before running these smaller experiments.

| Ablation | Question |
|---|---|
| No detail stream | Does retaining prediction error materially improve quality? |
| No coarse update | Is the update from detail into the coarse representation useful? |
| One scale only | Does the hierarchy help beyond a local model? |
| 2, 4, 6, 8, 10, 12 levels | How much context is useful per unit of compute? |
| Maximum lag 2, 4, 8, 16 | What is the best stencil width? |
| Shared versus unshared scale weights | Is weight sharing worth its parameter savings? |
| Full-rank versus low-rank predictor/update | What is the quality/compute tradeoff? |
| Single versus dual pairing phase | Is there a parity or boundary artifact? |
| Detail only / coarse only / both | How much does each path contribute? |
| Local path removed | Does the architecture lose syntax and exact short-range behavior? |
| Synthesis projections shared versus per-scale | What is the best parameter budget? |
| 2K/4K/8K/16K context | Does longer context produce useful gains? |

The most important experiments are the **detail stream**, **number of levels**, **weight sharing**, and **pair-alignment sensitivity**.

---

# 13. Failure modes and stop conditions

MINK-CPR must be rejected or redesigned if any of the following occur:

1. It cannot match a compact Transformer or Mamba/RWKV baseline at comparable total training compute.
2. It has lower training loss but materially worse exact-recall, code, Assembly, or long-context performance.
3. The top-down synthesis path is so expensive that the theoretical linear advantage disappears in actual throughput.
4. Small per-scale kernels underutilize the MI300X and cannot be fused efficiently.
5. Detail streams consume too much activation memory or make backward passes impractical.
6. Shared-scale weights cause significant negative transfer between fine and coarse representations.
7. Pair alignment produces measurable even/odd artifacts.
8. The model's effective context is far smaller than its nominal receptive field.
9. Performance collapses when moving from synthetic tasks to real code and technical documents.
10. The architecture requires a large auxiliary retrieval system to compensate for poor internal recall.

**Adoption criterion:** MINK-CPR is adopted only if it reaches a better validation-quality versus accelerator-compute frontier, or a materially better inference-memory/latency profile at acceptable quality, than the best fair baseline.

---

# 14. Implementation roadmap

1. Implement a reference PyTorch Predictive Split-Update Cell.
2. Implement strict causal indexing and future-perturbation tests.
3. Implement one pyramid with 2–4 levels.
4. Add top-down synthesis and next-token loss.
5. Verify backward gradients and exact tensor shapes.
6. Build a small parameter-count script and FLOP estimator.
7. Profile on the AMD GPU after access is approved.
8. Fuse only measured bottlenecks.
9. Train 20M–50M pilots and run the full ablation grid.
10. Compare against compact Transformer and Mamba/RWKV baselines.
11. Decide whether to proceed to 300M.
12. Scale to 500M and 750M only after the architecture passes the compute-efficiency test.

---

# 15. Questions Perplexity must challenge

The goal is not to get Perplexity to praise the idea. It must attempt to falsify it.

1. Does MINK-CPR materially overlap with lifting-scheme wavelet networks, multiresolution convolution, H-Net, MegaByte/MBLM, PSMs, WAT, or another architecture not listed here?
2. Is the proposed predict-the-second-half / correct-the-first-half operation mathematically equivalent to a known lifting transform or multiscale recurrent architecture?
3. Does the fixed pair hierarchy lose information or create harmful parity artifacts?
4. Is a bounded number of causal stencil taps sufficient for real long-range code, repository, and cybersecurity tasks?
5. Does the architecture have an efficient parallel training implementation, or is the claimed reduction in temporal work offset by gather/scatter and kernel-launch costs?
6. Can the same predictor/update weights work across token, phrase, line, paragraph, and document scales?
7. Does the top-down synthesis path restore enough detail for exact identifier, number, path, and code-span recall?
8. How does it compare fairly with Mamba-3, RWKV-7, Hyena, and a compact Transformer at 300M–750M?
9. What is the theoretical and measured compute cost per token for each block?
10. Does 10–11 levels actually provide the proposed effective context once all causal delays are accounted for?
11. What is the strongest counterexample where this architecture should fail?
12. What simpler architecture would achieve the same or better result with less implementation risk?
13. Are there recent 2025–2026 papers that make the claimed differentiators non-novel?
14. What experiment would most quickly prove that MINK-CPR is not worth pursuing?

## Required Perplexity output format

- **Verdict:** reject / revise / worth prototyping.
- **Closest prior art:** exact paper titles, dates, links, and overlap explanation.
- **Novelty assessment:** which elements are new combinations versus established mechanisms.
- **Mathematical audit:** causality, invertibility/information preservation, receptive field, compute and memory complexity.
- **Implementation audit:** likely GPU bottlenecks on AMD MI300X/ROCm.
- **Benchmark plan:** smallest experiments that can falsify the design.
- **Alternative design:** if a better non-Transformer architecture exists for this target.
- **Top ten risks:** ranked by severity and likelihood.
- **Final recommendation:** whether to prototype MINK-CPR, change it, or abandon it.

---

# 16. References and further reading

The following sources informed the initial research audit. They are not a complete literature review.

1. **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** (COLM 2024): https://proceedings.colm.cc/paper_files/paper/2024/hash/12564fe3900e4e2cefb52d4b4ad40625-Abstract-Conference.html
2. **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** (ICML 2024): https://proceedings.mlr.press/v235/dao24a.html
3. **Mamba-3: Improved Sequence Modeling using State Space Principles** (ICLR 2026): https://arxiv.org/abs/2603.15569
4. **RWKV-7 "Goose" with Expressive Dynamic State Evolution** (COLM 2025): https://proceedings.colm.cc/paper_files/paper/2025/hash/9246aa822579d9b29a140ecdac36ad60-Abstract-Conference.html
5. **Hyena Hierarchy: Towards Larger Convolutional Language Models** (ICML 2023): https://proceedings.mlr.press/v202/poli23a.html
6. **Sequence Modeling with Multiresolution Convolutional Memory** (ICML 2023): https://proceedings.mlr.press/v202/shi23f.html
7. **MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers** (NeurIPS 2023): https://papers.neurips.cc/paper_files/paper/2023/hash/f8f78f8043f35890181a824e53a57134-Abstract-Conference.html
8. **Multiscale Byte Language Models — A Hierarchical Architecture for Causal Million-Length Sequence Modeling** (2025 preprint): https://arxiv.org/abs/2502.14553
9. **Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net)** (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/f1aa53cac69ef6980ca4a911ffcf278b-Abstract-Conference.html
10. **Sequential Parallel Duality in Prefix Scannable Models** (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/4fef2f009c960581664363987fbe34d5-Abstract-Conference.html
11. **Wave-Attractor-Tree: A Hierarchical Binary Tree Reduction Architecture for Efficient Sequence Modeling** (arXiv preprint, 2026): https://arxiv.org/abs/2603.00812
12. **Titans: Learning to Memorize at Test Time** (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
13. **An Empirical Analysis of Compute-Optimal Large Language Model Training** (NeurIPS 2022): https://proceedings.neurips.cc/paper_files/paper/2022/hash/c1e2faff6f588870935f114ebe04a3e5-Abstract-Conference.html
14. **Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws** (ICML 2024): https://proceedings.mlr.press/v235/sardana24a.html
15. **Scaling Data-Constrained Language Models** (JMLR 2025): https://jmlr.org/papers/v26/24-1000.html
16. **AMD Instinct MI300X official specifications**: https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html
17. **AMD Primus 26.10: Training with Primus and Megatron-LM**: https://rocm.docs.amd.com/projects/primus/en/latest/02-user-guide/megatron-lm-training.html
18. **AMD ROCm 7.2.4 workload and kernel optimization guide**: https://rocm.docs.amd.com/en/docs-7.2.4/how-to/rocm-for-ai/inference-optimization/workload.html
19. **Lifting a Filter Bank** (MathWorks Wavelet Toolbox): https://www.mathworks.com/help/wavelet/ug/lifting-a-filter-bank.html
20. **Lifting Method for Constructing Wavelets** (MathWorks Wavelet Toolbox): https://www.mathworks.com/help/wavelet/ug/lifting-method-for-constructing-wavelets.html

---

# Final position

MINK-CPR is a serious, testable proposal for a compact non-Transformer language model. Its central hypothesis is that explicit predictive residuals plus progressively coarser causal representations can provide useful long-range context at linear sequence-length cost while preserving enough local detail for technical language.

It is **not yet demonstrated to be more efficient or more capable** than existing architectures. The correct next step is not to launch the full 300M run. It is to implement a small reference model, test strict causality, profile it on the actual AMD environment, and compare it against equal-budget baselines.

If it cannot win on measured quality per accelerator-hour, it should be rejected rather than defended because the design sounds original.

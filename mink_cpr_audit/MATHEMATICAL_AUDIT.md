# Independent mathematical audit of MINK-CPR

Audited sources: `MINK_AI_Architecture_Proposal_v0.2.md` and `MINK-CPR Adversarial Architecture Review.md` at commit `6525212adec0b445d98de0cc8d6225515e35ae61`. This is an independent derivation, not an endorsement of either document.

## Extracted proposal equations and operations

For level `l`, with `H^(0)` the causal local representation, the proposal defines

```text
a_i = H^(l-1)[2i]
b_i = H^(l-1)[2i+1]
p_i = P_l(a_i, q_i)
d_i = b_i - p_i
c_i = a_i + U_l(d_i)
C^l[i] = H^l[i] = c_i
j_l(t) = floor((t + 1) / 2^l) - 1
z_t = W_local h_t + sum_l(G^c_l(c^l[j_l(t)]) + G^d_l(d^l[j_l(t)]))
L_next = -sum_t log P(x[t+1] | x[0:t])
```

Its stated level-`l` span is `2^l`; local stencil offsets are `{0,1,2,4,8,16}` and coarse predictor lags `{1,2,4,8,16}`. It claims `T/2 + T/4 + ... < T`, predictor/update pair work proportional to `5 d r`, a block cost `O(T * channel_cost)`, stack cost `O(B*T*channel_cost)`, and bounded streaming core state `O(K*L*d)`.

The proposal intentionally leaves the exact functions `P`, `U`, `G`, scale processing, rank `r`, boundary handling, and stack wiring unspecified. Thus no unique 300M/500M/750M parameter count follows from the proposal; only its provisional `(d, blocks, vocab)` tuples `(1024,26,48K)`, `(1280,29,48K)`, and `(1536,31,48K)` are specified.

## Equations and numeric estimates introduced by the adversarial review

The review additionally states the non-general approximation `c^(L) ~= x_t0 + sum_k U_k(d^(k))`, a Transformer block estimate `12*T*d^2 + 4*T^2*d`, training compute `6*3e8*N_tok`, a gated redesign

```text
c = sigmoid(g) * a + (1-sigmoid(g)) * U(d),   g=W_g[a;d],
```

and numerical estimates including attention crossover `T~=3d`, CPR `20–25*T*d^2` per comparable block, 5–8x FLOP reduction at 32K, `~52*T*d` pyramid values for 26 blocks, and `O(K*L*d)` bounded state. The non-general coarse expansion is addressed below; the transformer FLOP expression is a conventional order estimate whose constants depend on MLP expansion, heads, and implementation; and the 20–25 coefficient cannot be derived from the proposal because its local/refinement/synthesis operators were unspecified. The gate is a valid candidate redesign, not part of the audited baseline.

## Dimensions and causality

Let `H^(l-1)` have shape `[B, n_(l-1), d]`, `m_l=floor(n_(l-1)/2)`, and a bottleneck width `r`.

| Operation | Shape |
|---|---|
| `a`, `b`, causal `q` | `[B, m_l, d]` |
| concatenated predictor input (this reference) | `[B, m_l, 2d]` |
| predictor bottleneck | `[B, m_l, r]` |
| `p`, `d`, `c`, `H^l` | `[B, m_l, d]` |
| completed-group gather for a token | `[B, T, d]` per level |
| synthesized `z` and logits' hidden input | `[B, T, d]` |
| tied output logits | `[B, T, V]` |

For a group `j` at level `l`, its original token range is `[j*2^l, (j+1)*2^l-1]`. It may be read at logit position `t` iff its endpoint is at most `t`, which gives exactly

```text
j <= floor((t + 1)/2^l)-1.
```

The proposal's completion clock is therefore correct, provided the local path is causal and invalid groups are masked rather than clamped. The reference exhaustively perturbs every strict future suffix for all `t` at lengths 16/32/64/128 and 2/3/4 levels; no changed earlier logit was observed.

## Information capacity and repeated updates

The review's D1 is directionally useful but stated too strongly. If `U: R^d -> R^d` factors through `R^r`, its Jacobian has rank at most `r`; **the incremental dependence of `c` on `d` through `U` is rank-limited locally**. But `c=a+U(d)` is still a vector in `R^d` and retains the `d` degrees of freedom in `a`. It is not mathematically correct to say the coarse stream "has capacity r".

For a fixed causal context and linear `P,U`,

```text
c = (I - U P_a)a + (I - U P_q)q + U b.
```

The direct linear map from `b` to `c` is `U`, so it has rank at most `r`; repeated levels compose and add such restricted paths. This establishes a real compression risk, but not the review's claimed literal expansion `x_t0 + sum U_k(d_k)`: `P`, `U`, and `q` are nonlinear/context dependent in the stated design, so that expression is not a valid general identity.

The full lifting representation is not automatically lossy: when `a`, `d`, and the causal context are retained, `b=d+P(a,q)`, and `a=c-U(d)` permit algebraic reconstruction under the same operators. MINK's *readout*, however, reads only the latest detail/coarse vector at each level. Old detail vectors may be retained in memory but are not directly available to later token positions. This is the important practical capacity limitation.

Repeated updates also do not prove saturation. They create a potentially ill-conditioned, ungated nonlinear composition. A gate/decay or delta-style write is a reasonable modification to test, but the review's D4 is a hypothesis, not a theorem.

## Corrected complexity and memory analysis

With the explicit reference operator, a predictor costs `2dr + dr = 3dr` multiplies per pair and an updater costs `dr + dr = 2dr`, for `5dr` per pair (up to constant activation and bias work). Thus

```text
sum_l 5dr floor(T/2^l) < 5Tdr.
```

This supports linear-in-`T` pyramid construction at fixed `L`. It does **not** by itself establish total block cost. Synthesis applies two `d x d` reads for every available level and token. If those projections are shared across levels, parameter count is reduced but work remains `Theta(L*T*d^2)`. If `L` grows as `Theta(log T)` to extend horizon, this term is `Theta(T*d^2*log T)`, not `Theta(T*d^2)`. A low-rank synthesis/readout is required to retain a strict linear-in-`T` cost with growing levels.

The forward pyramid retains `sum_l 2 floor(T/2^l) < 2T` vectors per block for coarse and detail results: under `2BTd` values before local/refinement activations and autograd saves. This is an order estimate, not a peak-training-memory calculation; PyTorch autograd, MLP activations, optimizer state, embeddings, and implementation copies add material memory. The review's `~52*T*d` for 26 blocks is the same leading `2BTd` count, but it is not a complete activation-memory estimate.

Inference requires recent stencil buffers, partial pairs, and whatever synthesis history is read. Fixed lag `K` and fixed `L` permit `O(KLd)` recurrent state; this says nothing about exact long-range recall. If `L` is increased with desired context, state grows at least linearly in `L`.

## Parameter derivation for the executable reference

The benchmark configuration is `V=64, d=32, r=8, L=3, B=3`, a kernel width `k=5`, shared predictor/update and shared reads **within each block**. Per block it has:

```text
local conv: k d^2 = 5,120
predictor: 3dr = 768
updater: 2dr = 512
level scales: Ld = 96
coarse/detail reads: 2d^2 = 2,048
2d refinement MLP + bias: 4d^2 + 3d = 4,192
LayerNorm: 2d = 64
total per block = 12,800
```

Tied embedding/output contributes `Vd + V = 2,112`; final normalization adds 64. Total is `3*12,800 + 2,112 + 64 = 40,576` parameters. The retrieval configuration has four levels, hence 40,672. The matched Transformer has 36,000 parameters (64-token embedding, 256-position table, three 32-wide four-head blocks, tied output).

## Gradient paths and optimization risks

`d=b-P(a,q)` gives gradients to `b` directly and to predictor inputs through `-P`; `c=a+U(d)` gives an identity path to `a` plus update/predictor paths. Residual block wiring gives another identity path. Therefore vanishing gradients are not a mathematical necessity. Risks are empirical: predictor/update gradients can be dominated by local/refinement paths; shared operators receive potentially conflicting scale gradients; every completed-group gather creates sparse temporal use; and scale-specific phase/boundary behavior may be hard to learn. Instrumenting update/detail/read contribution norms is appropriate. The observed nonzero norms rule out literal zero-update collapse in this run, but not functional irrelevance.

## Independent assessment of major review claims

| Claim | Audit result |
|---|---|
| Completion clock is correct | Confirmed. |
| Coarse stream has only `r` capacity | Incorrect as worded; only the direct incremental update has local rank at most `r`. |
| Detail must be inert | Unsupported theorem; plausible empirical risk. The ablation is required. |
| No content addressing | Confirmed for the stated baseline; it has only fixed stencils/pairing. |
| Ungated write must saturate | Plausible risk, not proven. |
| No-op is the inevitable optimizer solution | Unsupported. It is a falsifiable optimization hypothesis. |
| `10–11` levels proves useful 16K–32K context | False; it establishes a nominal path/receptive field, not useful capacity or freshness. |
| Pyramid construction is linear in T | Confirmed at fixed L, with the synthesis qualification above. |
| Bounded inference state | Confirmed for fixed K/L, contingent on an implemented streaming schedule. |

## Required corrections before any scale claim

1. Specify `P,U,G`, ranks, nonlinearities, scale processing, tail policy, padding, and streaming state exactly.
2. Report synthesis work separately; do not call weight sharing a FLOP reduction.
3. Treat nominal receptive field, fresh context, and retrievable information as distinct measurements.
4. Compare against a properly tuned causal Transformer and a selective/delta-state baseline before asserting efficiency or recall.

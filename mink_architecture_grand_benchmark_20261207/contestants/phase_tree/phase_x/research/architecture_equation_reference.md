# Phase X-A: Complete Mathematical Equation Reference (`PRAXIS-V1` & `PRAXIS-V2`)

**Verified Directly Against Source:** [`kram_ops.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/operations/kram_ops.py), [`praxis_blocks.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/memory/praxis_blocks.py), [`phase_ix/src/praxis_v2.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py)

---

## 1. Model Skeleton & Macro-Block Schedules

Given token sequence $z \in \{0, \dots, V-1\}^{B \times T}$:
$$x^{(0)} = E[z] \in \mathbb{R}^{B \times T \times d}, \qquad E \sim \mathcal{N}(0, d^{-1/2})$$
Linear weights $W \sim \mathcal{N}(0, 0.02^2)$ unless noted otherwise.

- **PRAXIS-V1 Schedule (`L = 4m`):** $\big[\text{KRAM} \to \text{Anchor-KV} \to \text{Anchor-SharedKV} \to \text{KRAM}\big]^m$
- **Frozen PRAXIS-V2 Schedule (`L = 4m`):** $\big[\text{Anchor-KV} \to \text{Anchor-SharedKV} \to \text{KRAM} \to \text{KRAM}\big]^m$

Final output (tied embedding):
$$\text{logits} = \text{RMSNorm}_{\text{FP32}}(x^{(L)})\, E^\top \in \mathbb{R}^{B \times T \times V}$$

---

## 2. Core Shared Submodules

### 2.1 `RMSNorm` (`FP32` variance reduction)
$$\text{RMSNorm}(x) = \gamma \odot \text{cast}\!\left(\frac{x_{\text{fp32}}}{\sqrt{\frac{1}{d}\|x_{\text{fp32}}\|_2^2 + \epsilon}}\right), \qquad \gamma = \mathbf{1}_d, \quad \epsilon = 10^{-6}$$

### 2.2 `LowRankKeyContext` (1-step strictly causal predecessor conditioning)
Input $u \in \mathbb{R}^{B \times T \times d}$, streaming state $\text{prev\_u} \in \mathbb{R}^{B \times 1 \times d}$ (zeros at $t=0$):
$$u_{\text{prev}, t} = \begin{cases} \text{prev\_u} & t = 0 \\ u_{t-1} & t \ge 1 \end{cases}, \qquad c_t = W_{\text{down}}\, u_{\text{prev}, t} \in \mathbb{R}^r$$
$$\Delta q_t = W_q\, c_t \in \mathbb{R}^{d}, \qquad \Delta k_t = W_k\, c_t \in \mathbb{R}^{d_k}\ \text{(omitted in Anchor-SharedKV)}, \qquad \text{next\_prev\_u} = u_{:, -1:, :}$$
- Parameters: $d r + r d + r d_k$ (`d_k = d` for KRAM, `d_k = h_kv d_h` for Anchor-KV, `0` for Anchor-SharedKV).

### 2.3 `SwiGLU`
$$\text{SwiGLU}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\big), \qquad W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{ffn}} \times d}, \; W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{ffn}}}$$

---

## 3. Exact `KRAMBlock` (V1) & `KRAMBlockV2` (Frozen V2) Equations

Given input $x \in \mathbb{R}^{B \times T \times d}$, let $H = h_q$, $d_h = d / H$:
1. **Input Norm & Context:** $u = \text{RMSNorm}(x)$, $(\Delta q, \Delta k, \text{prev\_u}') = \text{LowRankKeyContext}(u, \text{prev\_u})$.
2. **Projections & Normalization:**
   $$[q_{\text{raw}}, k_{\text{raw}}, v_{\text{raw}}] = W_{qkv}\, u$$
   $$q_t = q_{\text{scale}} \odot \frac{\text{reshape}(q_{\text{raw},t} + \Delta q_t)}{\|\cdot\|_2} \in \mathbb{R}^{H \times d_h}, \qquad q_{\text{scale, init}} = 1.5$$
   $$\hat{k}_t = \frac{\text{reshape}(k_{\text{raw},t} + \Delta k_t)}{\|\cdot\|_2} \in \mathbb{R}^{H \times d_h}, \qquad v_t = \text{reshape}(v_{\text{raw},t}) \in \mathbb{R}^{H \times d_h}$$
   *(Note: RoPE is NOT applied inside KRAM; unit L2 norm enforces $\|\hat{k}_t\|_2 = 1$.)*
3. **Scalar Per-Head Decay & Write Gates:**
   $$\alpha_t = \sigma(W_\alpha u_t + b_\alpha), \quad b_{\alpha,\text{init}} = 2.0 \;(\alpha_0 \approx 0.8808)$$
   $$\beta_t = \sigma(W_\beta u_t + b_\beta), \quad b_{\beta,\text{init}} = \begin{cases} 0.5 & \text{V1 } (\beta_0 \approx 0.6225) \\ 0.0 & \text{V2 } (\beta_0 = 0.5000) \end{cases}$$
4. **Exact Sequential Recurrence (`sequential_kram`, decay-before-delta):**
   For state $S_t \in \mathbb{R}^{B \times H \times d_h \times d_h}$ ($S_0 = 0$ or carried `matrix_state`):
   $$S^{\text{dec}}_t = \alpha_t S_{t-1}$$
   $$e_t = v_t - (S^{\text{dec}}_t)^\top \hat{k}_t \qquad (\text{predictive key-conditioned residual})$$
   $$S_t = S^{\text{dec}}_t + \beta_t\, \hat{k}_t\, e_t^\top = \alpha_t (I - \beta_t \hat{k}_t \hat{k}_t^\top) S_{t-1} + \beta_t \hat{k}_t v_t^\top$$
   $$y^{\text{raw}}_t = S_t^\top q_t \in \mathbb{R}^{H \times d_h}$$
5. **Exact Chunkwise Parallel WY Formulation (`chunk_kram`, block length $C$):**
   For chunk $n$ with steps $i \in \{0,\dots,C-1\}$:
   $$g_i = \sum_{j=0}^i \log \max(\alpha_j, 10^{-6})\ \text{(FP32)}, \qquad D_{ij} = \mathbf{1}_{i \ge j} e^{g_i - g_j}, \qquad D^{\text{strict}}_{ij} = \mathbf{1}_{i > j} e^{g_i - g_j}$$
   $$A_n = \big((\beta_n \hat{K}_n) \hat{K}_n^\top\big) \odot D^{\text{strict}}_n, \qquad L_n = I_C + A_n \ \text{(FP32 unitriangular)}$$
   $$U_n = L_n^{-1}(\beta_n V_n)\ \text{(FP32 solve)}, \qquad W_n = L_n^{-1}(\beta_n e^{g_n} \hat{K}_n)\ \text{(FP32 solve)}$$
   $$\tilde{V}_n = U_n - W_n S_{n-1} \qquad (\text{exact chunk residuals})$$
   $$Y^{\text{raw}}_n = \big((Q_n \hat{K}_n^\top) \odot D_n\big) \tilde{V}_n + (e^{g_n} Q_n) S_{n-1}$$
   $$S_n = e^{g_{C-1}} S_{n-1} + (\hat{K}_n \odot e^{g_{C-1} - g_n})^\top \tilde{V}_n$$
6. **Post-Memory Normalization, Gating & Residual Stream (`V1` vs `V2` Divergence!):**
   - **V1:** $x \leftarrow x + W_{\text{out}} \text{vec}(y^{\text{raw}})$ *(optional `head_gate` disabled in default V1)*
   - **V2:**
     $$y^{\text{norm}}_t = \text{RMSNorm}_{d_h}(y^{\text{raw}}_t), \qquad y^{\text{gated}}_t = y^{\text{norm}}_t \odot \sigma(W_{\text{og}} u_t + b_{\text{og}}),\quad b_{\text{og,init}} = 0.0$$
     $$x \leftarrow x + \gamma_{\text{res}} \odot W_{\text{out}}\, \text{vec}(y^{\text{gated}}), \qquad \gamma_{\text{res,init}} = 0.25 \cdot \mathbf{1}_d$$
   - Then both: $x \leftarrow x + \text{SwiGLU}(\text{RMSNorm}(x))$.

---

## 4. Exact `AnchorGQABlock` & `AnchorGQABlockV2` Equations

1. $u = \text{RMSNorm}(x)$, $(\Delta q, \Delta k, \text{prev\_u}') = \text{LowRankKeyContext}(u, \text{prev\_u})$.
2. $q_t = \text{RMSNorm}_{d_h}\big(\text{RoPE}(W_q u_t + \Delta q_t, \text{pos}_t)\big) \in \mathbb{R}^{h_q \times d_h}$.
3. **If `produce_kv = True` (`Anchor-KV`):**
   - $k^{\text{new}}_t = \text{RMSNorm}_{d_h}\big(\text{RoPE}(W_k u_t + \Delta k_t, \text{pos}_t)\big)$, $v^{\text{new}}_t = W_v u_t \in \mathbb{R}^{h_{kv} \times d_h}$.
   - **Value Residual:** If first anchor, $v_{\text{anchor0}} \leftarrow v^{\text{new}}$; else $v^{\text{new}} \leftarrow v^{\text{new}} + \lambda_v \odot v_{\text{anchor0}}$ ($\lambda_{v,\text{init}} = 0$). *(Note: `PRAXISState.v_anchor0` bug in `L >= 8` chunked streaming documented in `ISSUE-05`.)*
   - Concat to past cache: $(K, V) = \text{cat}((K_{\text{past}}, k^{\text{new}}), (V_{\text{past}}, v^{\text{new}}))$, exported as `shared_kv`.
   **Else (`Anchor-SharedKV`):** reuses $(K, V) = \text{shared\_kv}$ verbatim (`next_kv_cache = None`).
4. **Scaled Causal Attention:**
   $$\text{logits}_{h, t, s} = \frac{\exp(\tau_h)}{\sqrt{d_h}} \langle q_{h,t}, k_{\lfloor h / r_g \rfloor, s} \rangle + M_{t,s}, \qquad \tau_{h,\text{init}} = \begin{cases} 1.2 & \text{V1} \\ 1.5 & \text{V2} \end{cases}$$
   $$y_t = \text{softmax}(\text{logits}_{:, t, :}) V$$
5. **Residual:** $x \leftarrow x + W_o\, \text{vec}(y)$; $x \leftarrow x + \text{SwiGLU}(\text{RMSNorm}(x))$. *(V2 adds optional `anchor_diff_gate`, False by default.)*

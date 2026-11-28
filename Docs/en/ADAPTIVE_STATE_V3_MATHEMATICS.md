# Multi-Timescale Adaptive State V3 Mathematics
## Formal Mathematical Foundations of 4-Band Long-Horizon Recurrence with Selective Write Gating

### 1. Architectural Overview & Parameter Count

`PFAdaptiveStateV3` is an independently designed, multi-timescale recurrent neural architecture engineered for sustained byte-level language modeling without tokenizers. Operating on raw UTF-8 byte streams, it decouples temporal memory into four distinct recurrence bands spanning half-lives from fraction-of-a-byte local phonotactics to hundreds of bytes of discourse history.

- **Vocabulary:** $V = 264$ (256 raw byte values + 8 control tokens)
- **Input / Embedding Dimension:** $E = 352$
- **Fast Recurrent Band:** $D_f = 128$
- **Mid Recurrent Band:** $D_m = 128$
- **Slow Recurrent Band:** $D_s = 128$
- **Ultra-Slow Recurrent Band:** $D_u = 128$
- **Total Hidden State Dimension:** $D_{\text{total}} = D_f + D_m + D_s + D_u = 512$
- **Exact Verified Parameters:** **1,175,692 parameters** (`PFRTConfigID.pfrt1M_adaptive_v3`)

---

### 2. Continuous Softplus Retention Parameterization

Standard recurrent networks parameterize decay gates using sigmoid functions:
$$a(t) = \sigma(r(t)) = \frac{1}{1 + e^{-r(t)}}$$
While bounded in $(0, 1)$, as $r(t) \to \infty$, $a(t) \to 1.0$, which can lead to marginal numerical instability under repeated floating-point multiplication. Furthermore, the gradient $\sigma'(r)$ vanishes exponentially at both extremes.

`PFAdaptiveStateV3` introduces a continuous **Softplus Exponential Retention Parameterization**:
$$\lambda(t) = \text{softplus}(r(t)) = \ln(1 + e^{r(t)})$$
$$a(t) = \exp(-\lambda(t)) = \exp(-\text{softplus}(r(t)))$$

#### Mathematical Properties:
1. **Strictly Positive Decay Rate:** Since $\text{softplus}(r) > 0$ for all finite $r \in \mathbb{R}$, the decay rate $\lambda(t)$ is strictly positive.
2. **Strict Invariant Bounds:**
   $$\lim_{r \to -\infty} a(t) = \lim_{r \to -\infty} \exp(-e^r) = 1.0^-$$
   $$\lim_{r \to +\infty} a(t) = \lim_{r \to +\infty} \exp(-r) = 0.0^+$$
   Therefore, $a(t) \in (0, 1)$ strictly holds everywhere on $\mathbb{R}$ without edge saturation.
3. **Exact Half-Life Derivation:**
   In continuous time, the half-life $t_{1/2}$ of an exponential decay process satisfying $s(t) = s_0 e^{-\lambda t}$ is:
   $$e^{-\lambda t_{1/2}} = \frac{1}{2} \implies t_{1/2} = \frac{\ln 2}{\lambda} = \frac{\ln 2}{\text{softplus}(r)}$$

---

### 3. Four-Band Timescale Decomposition

The four bands are initialized with learned decay bias centers $b_R$:

| Band | State Dim | Bias $b_R$ | Softplus Rate $\lambda$ | Retention Factor $a$ | Half-Life $t_{1/2}$ | Functional Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fast Band** | 128 | $+1.5$ | $\approx 1.701$ | $\approx 0.182$ | **$\approx 0.41$ bytes** | Phonotactics, UTF-8 continuation bytes |
| **Mid Band** | 128 | $-0.5$ | $\approx 0.474$ | $\approx 0.622$ | **$\approx 1.46$ bytes** | Morpheme boundaries, short subwords |
| **Slow Band** | 128 | $-2.1$ | $\approx 0.116$ | $\approx 0.891$ | **$\approx 8.54$ bytes** | Word agreement, punctuation, clause syntax |
| **Ultra-Slow Band** | 128 | $-6.5$ | $\approx 0.0015$ | $\approx 0.9985$ | **$\approx 460.8$ bytes** | Discourse context, paragraph topics |

---

### 4. Recurrence Equations & Selective Write Gating

At step $t$, given embedded token $x_t \in \mathbb{R}^E$:

#### Fast Band (Independent Recurrence):
$$r_f(t) = x_t W_{R, f} + b_{R, f}$$
$$a_f(t) = \exp(-\text{softplus}(r_f(t)))$$
$$b_f(t) = x_t W_{B, f} + b_{B, f}$$
$$s_f(t) = a_f(t) \odot s_f(t-1) + b_f(t)$$
$$\tilde{s}_f(t) = \text{RMSNorm}(s_f(t)) \odot \gamma_f$$

#### Mid Band (Cross-Scale Fast $\to$ Mid Coupling):
$$r_m(t) = x_t W_{R, m} + b_{R, m}$$
$$a_m(t) = \exp(-\text{softplus}(r_m(t)))$$
$$b_m(t) = (x_t W_{B, m} + b_{B, m}) + \tilde{s}_f(t) W_{f \to m}$$
$$s_m(t) = a_m(t) \odot s_m(t-1) + b_m(t)$$
$$\tilde{s}_m(t) = \text{RMSNorm}(s_m(t)) \odot \gamma_m$$

#### Slow Band with Selective Write Gating:
High-persistence states can easily be corrupted by uninformative bytes (e.g. whitespace or filler characters). We introduce a learned data-dependent write gate:
$$g_{\text{write}, s}(t) = \sigma(x_t W_{w, s} + b_{w, s}) \in (0, 1)$$
$$b_s(t) = (x_t W_{B, s} + b_{B, s}) \odot g_{\text{write}, s}(t) + \tilde{s}_m(t) W_{m \to s}$$
$$s_s(t) = a_s(t) \odot s_s(t-1) + b_s(t)$$
$$\tilde{s}_s(t) = \text{RMSNorm}(s_s(t)) \odot \gamma_s$$

#### Ultra-Slow Band with Selective Write Gating ($t_{1/2} \approx 460.8$ bytes):
$$g_{\text{write}, u}(t) = \sigma(x_t W_{w, u} + b_{w, u}) \in (0, 1)$$
$$b_u(t) = (x_t W_{B, u} + b_{B, u}) \odot g_{\text{write}, u}(t) + \tilde{s}_s(t) W_{s \to u}$$
$$s_u(t) = a_u(t) \odot s_u(t-1) + b_u(t)$$
$$\tilde{s}_u(t) = \text{RMSNorm}(s_u(t)) \odot \gamma_u$$

---

### 5. Dynamic 4-Way Timescale Mixing & Output Projection

Rather than concatenating states with static weights, a content-dependent 4-way mixing router computes dynamic blending coefficients:
$$\mathbf{m}(t) = \text{softmax}(x_t W_{\text{mix}} + b_{\text{mix}}) \in \Delta^3$$
$$s_{\text{fused}}(t) = [\tilde{s}_f(t) \cdot m_0, \tilde{s}_m(t) \cdot m_1, \tilde{s}_s(t) \cdot m_2, \tilde{s}_u(t) \cdot m_3] \in \mathbb{R}^{512}$$

The fused multi-timescale representation is transformed by a Gated Feed-Forward Network and variance-calibrated output projection:
$$p(t) = s_{\text{fused}}(t) W_{\text{proj}} + b_{\text{proj}}$$
$$h(t) = \text{GELU}(p(t)) \odot \sigma(x_t W_{\text{gate}} + b_{\text{gate}})$$
$$\hat{h}(t) = \text{LayerNorm}(h(t))$$
$$z(t) = \hat{h}(t) W_{\text{out}} + b_{\text{out}} \in \mathbb{R}^V$$

Where $W_{\text{out}}$ is initialized with variance scale $\frac{0.05}{\sqrt{D_{\text{total}}}}$, ensuring that initial logit variance satisfies $\sigma^2 \le 0.15$ and initial cross-entropy loss begins near the uniform baseline $\ln(264) \approx 5.576$ nats.

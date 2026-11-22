# CH4_EQUATIONS.md — the correct equations for Chapter 4 (verified against the code)

Indices: n = card sequence (one card of one user), t = 1..T_n review index, u = u(n) user, i = i(n) item.
All states scalar (d = 1). LaTeX below is ready to use.

## 4.2 OU process and exact discretisation
SDE between reviews (rate may depend on n,t through κ):
  d\psi(s) = \lambda_{n,t}\,(\mu_{n,t} - \psi(s))\,ds + \sigma\, dW(s)
Solution over a gap \Delta t_{n,t} (μ and λ held constant over the gap):
  \psi_{n,t} = \phi_{n,t}\,\psi_{n,t-1} + (1-\phi_{n,t})\,\mu_{n,t} + w_{n,t},\quad w_{n,t}\sim\mathcal N(0, q_{n,t})
  \phi_{n,t} = e^{-\lambda_{n,t}\Delta t_{n,t}}
  q_{n,t} = \sigma^2\,\frac{1-e^{-2\lambda_{n,t}\Delta t_{n,t}}}{2\lambda_{n,t}}
Derivation sketch to include: integrating factor e^{λs}; Itô isometry gives
  Var = σ² ∫_0^{Δt} e^{-2λ(Δt-s)} ds = σ²(1-e^{-2λΔt})/(2λ).
Limits: λΔt→0: φ≈1-λΔt, q≈σ²Δt (random walk). λΔt→∞: φ→0, q→σ²/(2λ) (stationary variance).
Numerics: q computed as -σ² expm1(-2λΔt)/(2λ). Δt clipped to [0.01, 365] days.
First review: φ_{n,1}=0, q_{n,1}=1 (prior ψ_{n,1} ~ N(μ_{n,1}, 1)).
Note (one sentence): for a d-dimensional linear SDE the same quantities need a matrix exponential
(Van Loan 1978); with d = 1 they are the closed forms above, so it is not used.

## 4.3 Practice-dependent rate
  \lambda_{n,t} = \lambda\, e^{-\kappa C_{n,t}},\qquad C_{n,t} = \log\bigl(1 + \textstyle\sum_{s<t} y_{n,s}\bigr)
κ>0 ⇒ decay slows with successes; κ=0 is the learned-λ variant. Fitted κ is negative and unconverged (cite §6).

## 4.4 Equilibrium mean
  \mu_{n,t} = b_0 + \alpha_{u} + \beta_{i} + \gamma_{u}\,X_{n,t},\qquad X_{n,t} = y_{n,t-1},\ X_{n,1}=0
Hierarchy: α_u ~ N(0, τ²_α), β_i ~ N(0, τ²_β), γ_u ~ N(g_0, τ²_γ).

## 4.5 Observation model
  P(y_{n,t}=1 \mid \psi_{n,t}) = \sigma(\psi_{n,t}) = 1/(1+e^{-\psi_{n,t}})

## 4.6 Pólya–Gamma augmentation (Polson et al. 2013)
Identity (b = 1):
  \frac{(e^{\psi})^{y}}{1+e^{\psi}} = \tfrac12\, e^{\kappa_y \psi}\int_0^\infty e^{-\omega\psi^2/2}\, p_{PG}(\omega\mid 1,0)\,d\omega,\quad \kappa_y = y - \tfrac12
(Use the symbol k_t or \varkappa for y−½ to avoid clashing with the model's κ. Recommend k_{n,t} = y_{n,t} - 1/2.)
Conditional: ω | ψ ~ PG(1, ψ). Given ω, the likelihood in ψ is Gaussian:
  pseudo-observation z_{n,t} = k_{n,t}/\omega_{n,t}, variance 1/\omega_{n,t}.
PG(1,c) series:  \omega = \frac{1}{2\pi^2}\sum_{k=1}^{\infty}\frac{g_k}{(k-\tfrac12)^2 + c^2/(4\pi^2)},\ g_k \sim \text{Gamma}(1,1)
Implementation truncates at K = 200 terms (approximate, slightly biased low; not Devroye's exact sampler).
Mean: E[ω] = tanh(c/2)/(2c), → 1/4 as c → 0.

## 4.7 FFBS (scalar), given ω, φ, q, μ
Forward, t = 1..T (m_0, P_0 irrelevant because φ_1 = 0):
  a_t = \phi_t m_{t-1} + (1-\phi_t)\mu_t,\quad R_t = \phi_t^2 P_{t-1} + q_t
  K_t = R_t / (R_t + 1/\omega_t)
  m_t = a_t + K_t (z_t - a_t),\quad P_t = (1-K_t) R_t
Backward: \psi_T \sim N(m_T, P_T); for t = T-1..1:
  J_t = P_t\,\phi_{t+1}/R_{t+1}
  h_t = m_t + J_t(\psi_{t+1} - a_{t+1}),\quad H_t = P_t - J_t\,\phi_{t+1} P_t
  \psi_t \sim N(h_t, H_t)
Variances floored at 1e-12. Cost O(T) per sequence. Numba @njit(fastmath=True) kernel over all N sequences.

## 4.8 Effects update (conjugate Gaussian), given ψ
Write the transition residual r_{n,t} = ψ_{n,t} − φ_{n,t}ψ_{n,t−1} and design c_{n,t} = 1 − φ_{n,t}. Then
  r_{n,t} = c_{n,t}(b_0 + α_u + β_i + γ_u X_{n,t}) + w_{n,t},  w ~ N(0, q_{n,t})
— a weighted linear regression. For a group effect θ_g with prior N(m_0, v_0) and design d (d = c for
b0, α, β; d = c·X for γ):
  \text{prec}_g = \sum_{(n,t)\in g} d^2/q + 1/v_0,\quad \text{mean}_g = \text{prec}_g^{-1}\Bigl(\sum d\,\text{res}/q + m_0/v_0\Bigr)
Updated one block at a time: b0 (prior N(0,100)), α, β, γ (prior mean g0), then g0 ~ N given γ.
## Variances: Inverse-Gamma(a=2, b=1) prior → τ² | θ ~ IG(a + G/2, b + ½ Σ_g (θ_g − center)²).
## λ: random-walk MH on log λ, 5 proposals/sweep, prior log λ ~ N(log 0.05, 1.5²), bounds (1e−4, 20).
Target has σ² integrated out (IG(2, 0.5) prior):
  \log p(\lambda\mid\psi,\ldots) = -\tfrac12\sum\log c_{n,t} - (a_\sigma + n/2)\log(b_\sigma + S) + \log p(\log\lambda),
  with c_{n,t} = (1-e^{-2\lambda_{n,t}\Delta t})/(2\lambda_{n,t}), S = ½ Σ e²/c, e = ψ_t − φψ_{t−1} − (1−φ)μ_t.
Step size adapted in burn-in: step ← step·exp((acc − 0.3)/(it+1)^0.6), clipped to [0.01, 2].
## κ (optional): RW-MH, 5 proposals/sweep, prior N(0,1), |κ|<3. ## σ² | ψ, λ ~ IG(a_σ + n/2, b_σ + S).
Sweep order (Algorithm box): PG → FFBS → b0, α, β, γ, g0 → τ² → λ (MH) → κ (MH, optional) → σ².
Run: 2000 iterations, burn-in 1000, thin 4 → 250 draws, one chain, seed 0.

## 4.9 Prediction (one-step-ahead), for each kept draw g (≤ 100 draws, evenly spaced):
  a_t = φ_t m_{t−1} + (1−φ_t)μ_t,  R_t = φ_t² P_{t−1} + q_t
  p_t^{(g)} = σ\bigl(a_t / \sqrt{1 + \pi R_t/8}\bigr)   (probit approximation to E[σ(ψ)], ψ ~ N(a,R))
  then update with observed y_t using ω̄ = E[PG(1, a_t)] = tanh(a_t/2)/(2a_t):
  z = (y_t − ½)/ω̄,  K = R_t/(R_t + 1/ω̄),  m_t = a_t + K(z − a_t),  P_t = (1−K)R_t
  \hat p_t = \frac1G\sum_g p_t^{(g)}
Warm cards start from the last training state draw (psi_last); unseen users/cards use zero effects
and the prior. This update is an approximation (assumed-density), not exact.

## 4.10 Diagnostics
Split R̂ (Gelman & Rubin 1992; rank-normalised, Vehtari et al. 2021 in Task 3), bulk and tail ESS.
Gate: R̂ < 1.01 and ESS ≥ 400 for every monitored scalar. Benchmark run: single chain → split R̂ only.

## 4.12 Complexity per sweep (N = total review events): PG O(N·K) with K = 200 terms; FFBS O(N);
effects O(N); λ/κ MH O(N) per proposal (×5); memory O(N). One sweep ≈ 16 s at the benchmark scale.

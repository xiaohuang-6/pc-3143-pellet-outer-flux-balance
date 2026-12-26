# Outward Particle Flux in the Outer Pellet Deposition Zone Under ELM Suppression

**Problem:** `PC-3143` (`PC-003143`, *research_frontier*, `plasma` / `fusion-plasmas`)  
**Posing source:** M. Yoshida et al., *Transport and confinement physics: Chapter 2 of the special issue: on the path to tokamak burning plasma operation*, *Nucl. Fusion* **65**(3), 033001 (2025), [`doi:10.1088/1741-4326/ad8ced`](https://doi.org/10.1088/1741-4326/ad8ced) (Section 2.4.3.3, pp. 15–16; Fig. 5, p. 14).  
**Claim:** **Partial result** — `PC-3143` itself remains **open**.

---

## 1. Scope and Physical Transport Formulation

We model the flux-surface-averaged electron continuity equation in SI units on normalized minor radius $\rho = r/a \in [0, 1]$ with shaped toroidal shell volume Jacobian $V'(\rho) = 4\pi^2 R a^2 \kappa \rho$ and surface area $S(\rho) = V'(\rho)/a$:

$$\frac{\partial n_e}{\partial t} + \frac{1}{V'(\rho)}\frac{\partial}{\partial \rho}\!\Big(V'(\rho)\,\frac{\Gamma_e(\rho, t)}{a}\Big) = S_{\mathrm{ext}}(\rho, t), \qquad \Gamma_e(0, t) = 0, \qquad n_e(1, t) = n_{\mathrm{sep}}(t).$$

Following Section 2.4.3.3 of Yoshida et al. (2025) (p. 16), the outward radial particle flux in the outer pellet deposition zone ($\partial n_e/\partial r < 0$, spanning the pedestal top and pedestal toward the separatrix; $r/a \gtrsim 0.82$ in ITER) is decomposed additively into neoclassical, microturbulence, and 3D-field (RMP) contributions:

$$\Gamma_e(\rho, t) = \Gamma_{\mathrm{neo}} + \Gamma_{\mathrm{turb}}(\rho, t) + \Gamma_{\mathrm{RMP}}(\rho, t),$$

with

- **Neoclassical baseline:** $\Gamma_{\mathrm{neo}} = -D_{\mathrm{nc}}\,\partial_r n_e$ ($D_{\mathrm{nc}} \approx 0.0175$–$0.02\text{ m}^2/\text{s}$),
- **Asymmetric critical-gradient TEM turbulence:**
  $$D_{\mathrm{TEM}}(\rho, t) = D_{\mathrm{tem},0}\,f_t(\rho)\,\frac{1}{1 + c_\nu \nu_e^*(\rho,t)}\,\Phi_{\mathrm{drift}}(\operatorname{sgn}(R/L_n))\,\max\!\left(0,\; \left|\frac{R}{L_n}\right| - \left(\frac{R}{L_n}\right)_{\!\mathrm{crit}}\right)^{\!\gamma_s},$$
  where $f_t(\rho) = \sqrt{2\epsilon/(1+\epsilon)}$ ($\epsilon = \rho a / R$), $R/L_n = -R\,\partial_r n_e / n_e$, $\Phi_{\mathrm{drift}}(+) = 1$ in the **outer zone** ($\partial n_e/\partial r < 0$, unfavorable drifts), and $\Phi_{\mathrm{drift}}(-) = \Phi_{\mathrm{in}} \ll 1$ in the **inner hollow zone** ($\partial n_e/\partial r > 0$, favorable drifts + collisional damping, Garzotti et al. 2014),
- **Two-zone screened 3D RMP island transport** (Hu et al. 2019):
  $$D_{\mathrm{RMP}}(\rho, t) = \frac{D_{\mathrm{top}}}{1 + \nu_e^*(\rho_{\mathrm{top}})/\nu_c}\,e^{-\frac{(\rho - \rho_{\mathrm{top}})^2}{2 w_{\mathrm{top}}^2}} + \frac{D_{\mathrm{foot}}}{1 + \nu_e^*(\rho_{\mathrm{foot}})/\nu_c}\,e^{-\frac{(\rho - \rho_{\mathrm{foot}})^2}{2 w_{\mathrm{foot}}^2}},$$
  preserving resonant-field screening across the steep-gradient ETB between $\rho_{\mathrm{top}}$ and $\rho_{\mathrm{foot}}$.

### Time-Resolved Particle-Balance Protocol

Integrating the continuity equation over $[0, \rho]$ defines the exact interpretive flux estimator to compare against any model prediction $\Gamma_{\mathrm{mod}}(\rho, t)$:

$$\Gamma_{\mathrm{bal}}(\rho, t) = \frac{1}{S(\rho)}\int_0^\rho \!\Big(S_{\mathrm{ext}}(r', t) - \frac{\partial n_e}{\partial t}(r', t)\Big) V'(r')\,dr'.$$

Over a full pellet cycle $[t_0, t_0 + T_{\mathrm{cyc}}]$ in periodic steady state, exact storage cancellation gives the cycle-averaged flux balance:

$$\langle \Gamma_e(\rho) \rangle_T = \frac{1}{S(\rho)}\int_0^\rho \langle S_{\mathrm{ext}}(r') \rangle_T\,V'(r')\,dr'.$$

In `model.py`, this is discretized using flux-conservative finite volumes, Scharfetter–Gummel exponential face fitting, exact half-cell outer Dirichlet boundary distance $\Delta r/2$, implicit Backward-Euler (or Crank–Nicolson) time stepping, and Kahan-compensated cumulative summation. Instantaneous and cycle-integrated discrete residuals satisfy $\le 2.3 \times 10^{-13}$ (relative) on nonlinear ITER runs and $-2.151 \times 10^{-15}$ on linear Crank–Nicolson runs.

---

## 2. Certified Theorems on the Physical Continuity PDE

All four results are checked programmatically by pure-stdlib `verify.py` (exact output in `check_output.txt`).

### Theorem 1 — Exact Pellet-Cycle Balance and Stroboscopic Aliasing Identity

For a periodic source pulse $S_p(t)$ of period $T_{\mathrm{cyc}}$ sampled at $M$ equally spaced phases $t_m = t_0 + m T_{\mathrm{cyc}}/M$ ($m = 0, \dots, M-1$), the discrete Poisson summation formula gives the exact stroboscopic cycle-average bias:

$$\frac{1}{M}\sum_{m=0}^{M-1} \Gamma(\rho, t_m) - \langle \Gamma(\rho) \rangle_T = \sum_{k \in \mathbb{Z}\setminus\{0\}} \hat{\Gamma}_{kM}(\rho)\,e^{2\pi i k M t_0 / T_{\mathrm{cyc}}}.$$

*Verification:* On the Gaussian pellet pulse $\exp(-(( \phi - 0.15)/0.04)^2)$ sampled at the 4 stroboscopic phases $\{0.24975, 0.49975, 0.74975, 0.99975\}$ of the archived `PC-3143` prototype, `mean_exact = 0.070898`, `mean_M4_stroboscopic = 0.000498`, `max_pulse_at_saved_frames = 0.001992`, so **`99.298%` of the pulse mean is missed**, and the truncated Poisson aliasing sum agrees to `1.626e-07`. On the converged ITER 15 MA simulation below (`N = 64`, `100` steps/cycle, `60` cycles), `M = 4` stroboscopic sampling underestimates $\langle \Gamma_{\mathrm{sep}} \rangle_T$ by **`-39.78%`** for `TEM_only` and **`-35.58%`** for `coupled_TEM_plus_RMP`.

### Theorem 2 — Convexity Excess and Pulsing Pedestal Penalty (TEM + RMP)

Let the outward flux law be $\Gamma(g) = (D_0 + D_{\mathrm{RMP}})\,g + D_{\mathrm{stiff}}\,\phi(g)$ with $g = -\partial_r n_e$ (or $R/L_n$) and convex non-decreasing $\phi(g) = \max(0, g - g_c)^{\gamma_s}$ ($\gamma_s \ge 1$).

1. **Fixed-gradient Jensen excess:** For any periodic trajectory $g(t)$,
   $$\langle \Gamma(g(t)) \rangle_T - \Gamma(\langle g \rangle_T) = D_{\mathrm{stiff}}\big[\langle \phi(g) \rangle_T - \phi(\langle g \rangle_T)\big] \ge 0.$$
   In particular, even when the cycle-averaged gradient is **subcritical** ($\langle g \rangle_T \le g_c$), a pulse spending fraction $\delta \in (0, 1)$ at $g_{\mathrm{hi}} > g_c$ and $1-\delta$ at $g_{\mathrm{lo}} \le g_c$ generates exact excess outward flux $\delta D_{\mathrm{stiff}}(g_{\mathrm{hi}} - g_c)^{\gamma_s} > 0$.
2. **Closed-loop fixed-source corollary:** At periodic steady state with fixed cycle-averaged fueling rate $\Phi_{\mathrm{pel}}$, $\langle \Gamma_{\mathrm{sep}} \rangle_T = \Phi_{\mathrm{pel}}/S_{\mathrm{sep}}$ is locked by Theorem 1. Therefore, strict convexity forces a **lower cycle-averaged gradient and pedestal density** under pulsed shallow pellets than under continuous fueling of the same mean rate. For linear transport ($D_{\mathrm{stiff}} = 0$, i.e. baseline or RMP-only), pulsed and continuous steady states yield identical cycle-averaged density profiles.
3. **Competing RMP effects (regime-dependent sign, no universal law):** Adding linear $D_{\mathrm{RMP}} > 0$ produces two competing effects in the spatially resolved PDE. First, it lowers the cycle-averaged pedestal gradient toward or below $g_c$, silencing TEM under continuous fueling (at the reference point of Section 4, continuous `R/L_n` at $\rho = 0.93$ falls from `4.513` to `2.387 < 4.0`, giving `D_TEM = 0.000`). Second, the linear $D_{\mathrm{RMP}}$ channel also carries part of the transient pellet flux, reducing the peak supercritical gradient (`max R/L_n` for $\rho \ge 0.82$: `6.752` vs `7.318`), halving the pulsed cycle-mean `D_TEM` (`0.052` vs `0.104`), and diluting TEM's peak diffusive share (`D_TEM / D_tot = 0.547` vs `0.823`). Depending on which effect dominates, RMPs can **either amplify or attenuate** the pulsing-vs-continuous penalty: across the 30-cell $(D_0, s_{\mathrm{RMP}})$ scan of Section 4, the ratio varies from **`2.47×`** amplification (`D_0 = 0.05`, `s_RMP = 0.5`) to **`0.14×`** attenuation (`D_0 = 0.40`, `s_RMP = 2.0`), giving **`0.52×`** only at the illustrative reference coefficients (`D_0 = 0.25`, `s_RMP = 1.0`). *(Revision 1 withdrew the unconverged `5.4×` claim; Revision 2 clarifies that neither sign is universal.)*

*Verification:* Subcritical test ($\langle g \rangle = 3.5 < g_c = 4.0$, $\delta = 0.10$, $g_{\mathrm{hi}} = 8.0$, $g_{\mathrm{lo}} = 3.0$, $D_0 = 0.25$, $D_{\mathrm{stiff}} = 0.35$, $\gamma_s = 1.5$): `mean_Gamma_pulsed = 1.155`, `Gamma_at_mean_g = 0.875`, exact excess `0.28`, lower-bound residual `5.551e-17`. Supercritical two-point gap (`g = 5, 9`): `0.312906`; supercritical pulse gap: `0.097435`. Setting $\gamma_s = 0.5$ violates supercritical convexity and is caught by tamper test `T1`.

### Theorem 3 — Green's-Function Escape Probability With Spatially Varying $D, V$ and Screened RMP Zones

For the linear steady-state advection–diffusion operator $\frac{1}{V'}\partial_\rho(V'(-D\partial_r n + V n)) = S_0 \delta(\rho - \rho_d)/(V'\,a)$ on $[\rho_{\mathrm{core}}, 1]$ with absorbing boundaries $n(\rho_{\mathrm{core}}) = n(1) = 0$, define the Peclet potential and weighted diffusive resistance:

$$\Phi(\rho) = \int_\rho^1 \frac{V(u)\,a}{D(u)}\,du, \qquad w(u) = \frac{e^{\Phi(u)}}{V'(u)\,D(u)}.$$

Then the fraction of particles deposited at $\rho_d$ that escape outward across the separatrix $\rho = 1$ (rather than fueling inward to $\rho_{\mathrm{core}}$) is exactly:

$$P_{\mathrm{escape}}(\rho_d) = \frac{\int_{\rho_{\mathrm{core}}}^{\rho_d} w(u)\,du}{\int_{\rho_{\mathrm{core}}}^{1} w(u)\,du}.$$

*Proof sketch:* On each side of $\rho_d$, the flux $J = V'(-D\partial_r n + V n)$ is constant; multiplying by the integrating factor $e^{-\Phi(\rho)}$ gives $-D e^{-\Phi}\partial_r(e^\Phi n) = J/V'$, hence $n(\rho_d) = J_{\mathrm{out}}\int_{\rho_d}^1 w\,du = -J_{\mathrm{in}}\int_{\rho_{\mathrm{core}}}^{\rho_d} w\,du$, with $J_{\mathrm{out}} - J_{\mathrm{in}} = S_0$. Solving for $J_{\mathrm{out}}/S_0$ yields the exact ratio above. $\square$

*Corollary (RMP monotonicity for $V = 0$, or $V \ge 0$ with $V V'$ nondecreasing on $[\rho_d, 1]$):* Increasing $D \to \tilde{D} = D + D_{\mathrm{RMP}}$ with $D_{\mathrm{RMP}} \ge 0$ supported strictly on $(\rho_d, 1)$ (and positive on a set $E$ of positive measure) **strictly increases $P_{\mathrm{escape}}(\rho_d)$** (lowering fueling efficiency $\eta_{\mathrm{fuel}} = 1 - P_{\mathrm{escape}}$) provided either $V \equiv 0$ on $(\rho_d, 1)$, or $V \ge 0$ and the product $V(u)\,V'(u)$ is nondecreasing on $[\rho_d, 1]$. (In our toroidal geometry $V'(\rho) \propto \rho$, this covers any nonnegative nondecreasing $V(\rho)$, including constant $V \ge 0$ and $V(\rho) = V_{\mathrm{edge}}\,\rho$.)

*Proof of corollary:* Write $P_{\mathrm{escape}}(\rho_d) = 1 / (1 + M/N)$ with $N = \int_{\rho_{\mathrm{core}}}^{\rho_d} w\,du$, $M = \int_{\rho_d}^1 w\,du$, and set $k(u) = 1/D(u)$ and $\alpha(u) = \int_{\rho_d}^u V(r)\,a\,k(r)\,dr$. Because $\tilde{D} = D$ on $[\rho_{\mathrm{core}}, \rho_d]$, setting $\Delta\Phi(\rho_d) = \Phi(\rho_d) - \tilde{\Phi}(\rho_d)$ gives $\tilde{N} = e^{-\Delta\Phi(\rho_d)} N$, and since $\tilde{\Phi}(u) + \Delta\Phi(\rho_d) = \Phi(\rho_d) - \tilde{\alpha}(u)$,
$$\frac{\tilde{M}}{\tilde{N}} = \frac{e^{\Phi(\rho_d)}}{N}\int_{\rho_d}^1 \frac{\tilde{k}(u)}{V'(u)}\,e^{-\tilde{\alpha}(u)}\,du.$$
Note that $V \ge 0$ alone does **not** suffice, because decreasing $k$ on $(\rho_d, 1)$ reduces both the prefactor $\tilde{k}(u)$ and $\tilde{\alpha}(u)$ (the latter increases $e^{-\tilde{\alpha}(u)}$). If $V \equiv 0$ on $(\rho_d, 1)$, then $\tilde{\alpha} \equiv 0$ and $\int_{\rho_d}^1 (\tilde{k}/V')\,du < \int_{\rho_d}^1 (k/V')\,du$ immediately. Otherwise, let $u_* = \inf\{u \in [\rho_d, 1] : V(u) > 0\}$. Since $V V'$ is nondecreasing and $V' > 0$, we have $V = 0$ on $[\rho_d, u_*)$ and $V V' > 0$ on $(u_*, 1]$, so $g(u) := 1/(a\,V'(u)\,V(u))$ is positive, finite, and nonincreasing on $(u_*, 1]$. Using $\frac{k(u)}{V'(u)} e^{-\alpha(u)} = g(u)\,\frac{d}{du}(1 - e^{-\alpha(u)})$, Riemann–Stieltjes integration by parts on $[u_* + \epsilon, 1]$ gives
$$\int_{u_*+\epsilon}^1 \frac{k(u)}{V'(u)}\,e^{-\alpha(u)}\,du = g(1)\big(1 - e^{-\alpha(1)}\big) - g(u_*+\epsilon)\big(1 - e^{-\alpha(u_*+\epsilon)}\big) + \int_{(u_*+\epsilon, 1]} \big(1 - e^{-\alpha(u)}\big)\,(-dg(u)).$$
Monotonicity of $VV'$ yields $0 \le g(u_*+\epsilon)(1 - e^{-\alpha(u_*+\epsilon)}) \le g(u_*+\epsilon)\,\alpha(u_*+\epsilon) \le \int_{u_*}^{u_*+\epsilon} \frac{k(r)}{V'(r)}\,dr \to 0$ as $\epsilon \to 0^+$, and monotone convergence ($-dg \ge 0$) gives
$$\int_{\rho_d}^1 \frac{k(u)}{V'(u)}\,e^{-\alpha(u)}\,du = \int_{\rho_d}^{u_*} \frac{k(u)}{V'(u)}\,du + g(1)\big(1 - e^{-\alpha(1)}\big) + \int_{(u_*, 1]} \big(1 - e^{-\alpha(u)}\big)\,(-dg(u)).$$
Since $\tilde{k} \le k$ everywhere (strictly on $E$), we have $\tilde{\alpha}(u) \le \alpha(u)$ everywhere, so no term increases; if $|E \cap (\rho_d, u_*)| > 0$ the first integral strictly decreases, while if $|E \cap (u_*, 1)| > 0$ then $\tilde{\alpha}(1) < \alpha(1)$ and $g(1) > 0$, strictly decreasing the boundary term. Hence $\tilde{M}/\tilde{N} < M/N$ and $\tilde{P}_{\mathrm{escape}}(\rho_d) > P_{\mathrm{escape}}(\rho_d)$. $\square$

*Verification and non-monotonic $V \ge 0$ counterexample:*
- **Linear pinch ($V(\rho) = 0.15\,\rho$, $VV' \propto \rho^2$ strictly increasing):** On ITER geometry ($R = 6.2\text{ m}$, $a = 2.0\text{ m}$, $\kappa = 1.75$, $\rho_{\mathrm{core}} = 0.60$, $\rho_d = 0.82$, $D_0 = 0.25\text{ m}^2/\text{s}$, RMP island $D_{\mathrm{RMP}} = 2.0\text{ m}^2/\text{s}$ at $\rho = 0.95$, $w = 0.02$), analytic vs 200-cell Scharfetter–Gummel PDE (at source cell center `0.819`) agree to **`1.0e-05`**: `P_escape` rises from `0.654411` (PDE `0.654412`) to `0.748053` (PDE `0.748043`), `delta_P_escape_RMP = +0.093642`.
- **Additional sufficient-regime checks (exact $\rho_d = 0.82$):** $V = 0$ (`0.611509 -> 0.720019`, `+0.108510`); constant $V = 0.15\text{ m/s}$ (`0.667723 -> 0.759144`, `+0.091421`); piecewise nondecreasing $V = 0.15\,\mathbf{1}_{\rho \ge 0.90}\text{ m/s}$ (`0.618741 -> 0.720884`, `+0.102143`).
- **Counterexample showing $V \ge 0$ alone is insufficient** *(Revision 1 correction)*: With $\rho_{\mathrm{core}} = 0.6$, $\rho_d = 0.82$, $a = 2\text{ m}$, $D = 0.25\text{ m}^2/\text{s}$, $g(\rho) = \exp(-(\rho - 0.87)^2 / (2 \cdot 0.01^2))$, $V(\rho) = 5g(\rho)\text{ m/s}$, and $D_{\mathrm{RMP}}(\rho) = 2g(\rho)\text{ m}^2/\text{s}$ for $\rho > \rho_d$, $P_{\mathrm{escape}}$ **falls** from **`0.742711`** to **`0.698126`** (`delta = -0.044585`; 400-cell SG PDE at `r_src = 0.8195`: `0.741263` to `0.696764`, analytic-vs-PDE error `2.0e-06`). Physically, localized diffusion suppresses the co-located outward pinch barrier $V/D$. Caught by tamper test `T11`.

### Theorem 4 — Discrete Stability, Positivity, and Numerical Convergence

For the 1D advection–diffusion finite-volume operator with cell diffusion number $r = D\Delta t/\Delta x^2$ and upwind CFL $c = |V|\Delta t/\Delta x$:

- **Explicit forward Euler** preserves positivity (discrete M-matrix) iff $2r + c \le 1$. For the archived `PC-3143` `solve.cpp` bounds ($D \le 0.12174$, $V \le 0.03$, $\Delta t = 0.0004$), `N = 64` gives `2r + c = 0.39969 <= 1` (safe), whereas halving $\Delta x$ to **`N = 128` at fixed $\Delta t$ gives `2r + c = 1.59721 > 1` (unstable)**.
- **Scharfetter–Gummel + Backward Euler** yields a strictly diagonally dominant M-matrix for all $\Delta t > 0$ and all cell Peclet numbers $\mathrm{Pe} = V\Delta x/D$, guaranteeing unconditional stability and positivity.
- **Exact steady-state convergence** ($D = 0.034$, $v_0 = 0.03$, $f_R = 0.2$, static Gaussian source matching the cycle-averaged pellet source):
  - First-order upwind + half-cell ghost-cell Robin BC (`solve.cpp`): `L2(N=64) = 7.6335e-03`, order **`0.995`**.
  - Scharfetter–Gummel + exact half-cell Dirichlet BC (`model.py`): `L2(N=64) = 5.9363e-05`, order **`2.001`** (**`128.6×` lower error** at the same `N = 64`).
- **Temporal convergence** (`N = 64`, `T = 1.6`): BE order **`1.000`**, Crank–Nicolson order **`2.017`** with Kahan-compensated mass balance **`-2.151e-15`**.

---

## 3. Experimental Comparisons (Bundled Primary-Source Data)

### 3.1 MAST `#24743` Post-Pellet Relaxation: Uniform-$D$ and Matched $D_{\mathrm{out}}$ Scans

Data extracted with **zero pixel digitization error** from the `arXiv:1403.6005` IDL vector figures (`fig2ter.epsi`, 624 Thomson-scattering markers; `integrals_ter.epsi`, 8 core-integral points) and Table 1 of Garzotti et al. (*Plasma Phys. Control. Fusion* **56**, 035004, 2014; cited as `[85]` in Yoshida et al. 2025). Table 1 shows the exact sign reversal of $R/L_{n_e}$ across the ablation peak: inner surface $\sqrt{\psi_N} = 0.69$: `1.47 → -7.47 → -3.93` (TEM stabilized by favorable drifts + collisions); outer surface $\sqrt{\psi_N} = 0.85$: `1.06 → 4.75 → 3.31` (TEM driven unstable by steepened negative gradient).

Initializing at `t_0 + t_abl = 317.8 ms` (`binned_peak = 9.639e19 m^-3`, note ~10% offset vs Table 1 smoothed TRANSP-mapped `8.51e19 m^-3`) and evolving `6.0 ms` to `323.8 ms` (`binned_peak = 7.775e19 m^-3`; nonlinear asymmetric-TEM steps converged via damped Picard to `tol = 1e-10`, `nonconverged_steps = 0`), we compare the literature-quoted point values alongside matched 1-parameter scans of uniform $D$ and asymmetric $D_{\mathrm{out}}$ (at fixed $D_{\mathrm{in}} = 0.0175\text{ m}^2/\text{s}$; full tables in [`data/round2_scans_pc3143.json`](data/round2_scans_pc3143.json)):

**Literature-quoted point comparisons (0 free parameters):**

| Model | `RMSE_all` ($10^{19}\text{ m}^{-3}$) | `RMSE_outer` ($0.77\text{–}0.96$) | `RMSE_inner` ($0.55\text{–}0.77$) | Core gain $317.8\text{–}323.8\text{ ms}$ ($10^{19}$) | Core fuel frac (%) | Edge loss ($10^{19}$) | Rel. balance err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static (`t_0 + t_abl`) | 0.965 | 1.271 | 0.497 | — | — | — | — |
| Neoclassical ($D = 0.0175\text{ m}^2/\text{s}$) | 0.833 | 1.080 | 0.470 | 0.239 | 0.79 | -0.028 | `1.37e-15` |
| Symmetric ($D = 1.5\text{ m}^2/\text{s}$, Valovič 2013) | 0.938 | 1.093 | 0.751 | 2.765 | 14.08 | 5.546 | `-2.55e-15` |
| Asymmetric TEM ($D_{\mathrm{out}} = 2.0$, $D_{\mathrm{in}} = 0.0175\text{ m}^2/\text{s}$) | 0.801 | 0.995 | 0.542 | 0.160 | 0.37 | 7.626 | `1.13e-13` |

**Matched 1-parameter scans (`Uniform D` vs `Asymmetric D_out` at $D_{\mathrm{in}} = 0.0175\text{ m}^2/\text{s}$):**

| $D$ or $D_{\mathrm{out}}$ ($\text{m}^2/\text{s}$) | Uniform `RMSE_all` | Uniform `RMSE_out` | Uniform `RMSE_in` | Uniform fuel (%) | Asym `RMSE_all` | Asym `RMSE_out` | Asym `RMSE_in` | Asym fuel (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.633 | 0.782 | 0.435 | 3.70 | 0.702 | 0.879 | 0.462 | 0.79 |
| 0.20 | 0.518 | 0.580 | 0.448 | 6.15 | 0.592 | 0.709 | 0.444 | 0.79 |
| **0.30** | **0.477** | 0.470 | 0.483 | **7.92** | 0.505 | 0.580 | 0.418 | 0.79 |
| 0.40 | 0.478 | **0.433** | 0.518 | 9.26 | — | — | — | — |
| 0.50 | 0.504 | 0.455 | 0.549 | 10.32 | 0.363 | 0.400 | 0.322 | 0.79 |
| **0.70** | 0.592 | 0.584 | 0.600 | 11.83 | **0.299** | **0.346** | 0.244 | **0.78** |
| 1.00 | 0.738 | 0.808 | 0.661 | 13.18 | 0.374 | 0.465 | 0.251 | 0.77 |
| 1.50 | 0.938 | 1.093 | 0.751 | 14.08 | 0.606 | 0.756 | 0.403 | 0.68 |
| 2.00 | 1.080 | 1.281 | 0.833 | 14.16 | 0.801 | 0.995 | 0.542 | 0.37 |

*What these data actually support (Revision 2 correction):* These MAST comparisons **do not** validate the fixed parameter pair $(D_{\mathrm{out}} = 2.0, D_{\mathrm{in}} = 0.0175)$ over uniform diffusion in general. Although `D_out = 2.0` beats the literature-quoted `D = 1.5` benchmark (`0.801` vs `0.938` overall, `0.995` vs `1.093` outer), **smaller uniform diffusivities substantially outperform it**: uniform `D = 0.30 m^2/s` achieves `0.477` overall, `0.470` outer, and `0.483` inner RMSE with **`7.92%`** core fueling (vs `6.5%` reported by Garzotti et al.; `D = 0.20` gives `6.15%`). Conversely, a matched 1-parameter scan of `D_out` lowers profile RMSE further — reaching **`0.299`** overall (`0.346` outer, `0.244` inner) near **`D_out = 0.70 m^2/s`** — **but** still yields only **`0.78%`** core fueling (`0.37%–0.79%` across the entire `D_out` scan). Thus the profile shape favors moderate asymmetric outward relaxation ($D_{\mathrm{out}} \sim 0.7\text{ m}^2/\text{s}$), whereas the observed `6.5%` core density rise (`0.887e19` over `317.8–323.8 ms`, `1.517e19` over `315.0–322.0 ms` vs paper text `1.45e19`) cannot be explained by a purely neoclassical inner zone ($D_{\mathrm{in}} = 0.0175\text{ m}^2/\text{s}$), consistent with the ELM burst during `316–321 ms` and/or residual inner-zone transport. Tamper test `T13` guards against reasserting that fixed `D_out = 2.0` beats all uniform `D`.

### 3.2 DIII-D ISS $n=2$ RMP Density Pump-Out Scan (1 Fitted Parameter + LOSO CV)

Data from Hu et al. (*Phys. Plasmas* **26**, 120702, 2019, `arXiv:1910.13959`), tick-calibrated from 300-dpi rendering of Fig. 5a (major x-tick calibration residual `<= 0.0135e19 m^-3`, y-tick residual `<= 0.0368%`, visually verified via crosshair overlay). Holding `D_perp = 1.0 m^2/s` fixed from TRANSP/Porter, island locations fixed at `psi_N = 0.93` (`q=8/2`) and `0.99` (`q=11/2`), width `0.010`, and `f_sep = 0.28` (Fig. 4), we fit **one** scalar amplitude $D_{\mathrm{foot},0} = 1.1537\text{ m}^2/\text{s}$ under pure semi-collisional $1/\nu_e^*$ scaling $D_{\mathrm{RMP}} \propto 2.8 / n_{e,q=4}$ (with $D_{\mathrm{top}} = 0.25\,D_{\mathrm{foot}}$):

| Shot | $n_{e,q=4}$ ($10^{19}\text{ m}^{-3}$) | Exp $-\Delta n_e/n_e$ (%) | TM1 (%) | Model in-sample (%) | Model LOSO (%) | $D_{\mathrm{foot,eff}}$ ($\text{m}^2/\text{s}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `158115` (ELM-suppressed) | 2.802 | `16.94 ± 1.93` | 14.69 | 16.48 | 16.26 | 1.153 |
| `159327` | 3.300 | `15.24 ± 1.80` | 13.09 | 14.86 | 14.70 | 0.979 |
| `159326` | 3.810 | `13.49 ± 1.52` | 11.74 | 13.51 | 13.52 | 0.848 |
| `161202` | 7.410 | `7.04 ± 1.98` | 6.35 | 8.30 | 8.49 | 0.436 |

- In-sample RMSE = **`0.70%`**, leave-one-shot-out (LOSO) CV RMSE = **`0.85%`** (every shot within `1 sigma` of measurement error).
- For fair comparison, TM1 two-fluid MHD achieves `1.82%` RMSE against experiment with **zero** fitted parameters.
- *Caveat:* These DIII-D discharges are **no-pellet** RMP baselines isolating the 3D-field pump-out channel independently of transient pellet steepening.

---

## 4. ITER 15 MA / 5.3 T / `Q=10` Outer Deposition Zone Prediction

Using the tick-calibrated pre- and post-pellet (`90 mm^3`) density profiles from Yoshida et al. (2025) Fig. 5 (p. 14; reproduced from Polevoi et al., `[83]`), we evolve the coupled SI continuity PDE (`N = 64`, `100` steps/cycle, $R = 6.2\text{ m}$, $a = 2.0\text{ m}$, $\kappa = 1.75$, `n_sep = 4.6e19 m^-3`, `5.704e21` particles per pulse, $f_{\mathrm{pel}} = 2.0\text{ Hz}$, $\sigma_t = 12\text{ ms}$) for **60 full cycles** (`30.0 s`) to exact periodic steady state (`out_over_pel_cyc = 1.0000` in every case), solving each nonlinear Backward-Euler time step with exact **analytic tridiagonal Newton** to relative residual `||R||_inf / scale < 1e-12` (`0` nonconverged steps; linear cases solved directly in 1 pass). We compare **pulsed shallow pellets** vs **continuous fueling** at the exact same mean throughput:

| Case | Mode | $n_{\mathrm{ped}}(\rho=0.90)$ ($10^{19}$) | $n_{\mathrm{core}}$ ($10^{19}$) | $\langle\Gamma_{\mathrm{sep}}\rangle_T$ ($10^{20}\text{ m}^{-2}\text{s}^{-1}$) | Peak / Min $\Gamma_{\mathrm{sep}}$ ($10^{20}$) | `M=4` alias bias (%) | Pulsing $\Delta n_{\mathrm{ped}}$ (%) | Pulsing $\Delta n_{\mathrm{core}}$ (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_D0` | pulsed / cont | 5.5693 / 5.5693 | 6.2062 / 6.2062 | 0.1332 / 0.1332 | 0.2523 / 0.0707 | -3.63 | 0.000 | 0.000 |
| **`TEM_only`** | pulsed / cont | **5.1639 / 5.3232** | **5.6819 / 5.9396** | 0.1332 / 0.1332 | **0.9574 / 0.0452** | **-39.78** | **-2.993** | **-4.339** |
| `RMP_only` | pulsed / cont | 4.9587 / 4.9587 | 5.5832 / 5.5832 | 0.1332 / 0.1332 | 0.4715 / 0.0447 | -17.50 | 0.000 | 0.000 |
| `coupled_TEM_plus_RMP` | pulsed / cont | 4.8812 / 4.9587 | 5.3958 / 5.5599 | 0.1332 / 0.1332 | 0.8685 / 0.0354 | -35.58 | **-1.563** | **-2.951** |

*Revision 1 correction (withdrawal of `5.4×` RMP amplification claim):* In the initial submission, 3 fixed Picard passes at `100` steps/cycle left the nonlinear residual unconverged — the last Picard pass still changed the density by up to **`46.93%`** for `TEM_only` (cycle 0, step 0; **`9.99%`** even in cycle 19) and **`33.35%`** for `coupled_TEM_plus_RMP` (`4.68%` in cycle 19). That under-resolution distorted `TEM_only` from **`-2.993%`** to `-0.264%` (and flipped its `M=4` aliasing bias to `+11.96%`). With every time step converged to `< 1e-12`, **the ordering reverses**: `coupled_TEM_plus_RMP` has a *smaller* relative pulsing penalty (`-1.563%`) than `TEM_only` (`-2.993%`, ratio `0.52×`). The earlier statement that RMPs amplify the pulsing penalty `5.4×` is withdrawn.

### Grid, Time-Step, and Spin-Up Refinement (`tol = 1e-12`, full archive in [`data/iter_convergence_pc3143.json`](data/iter_convergence_pc3143.json))

All 12 refinement runs (computed via Slurm CPU job, max Newton residual `<= 1.00e-12`, `0` nonconverged steps) confirm stability of the converged penalties and the reversed ordering:

| `N` | Steps/cycle | Cycles | `TEM_only` $\Delta n_{\mathrm{ped}}$ (%) | `coupled_TEM_plus_RMP` $\Delta n_{\mathrm{ped}}$ (%) | `TEM_only` `out/pel` | `TEM_only` `M=4` bias (%) | `coupled` `M=4` bias (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 100 | 20 | -2.953 | -1.574 | 1.0067 | -39.78 | -35.51 |
| 64 | 100 | 40 | -2.993 | -1.563 | 1.0001 | -39.78 | -35.58 |
| 64 | 100 | 60 | **-2.993** | **-1.563** | **1.0000** | -39.78 | -35.58 |
| 64 | 200 | 20 | -2.994 | -1.607 | 1.0067 | -40.83 | -36.61 |
| 64 | 200 | 60 | -3.036 | -1.595 | 1.0000 | -40.83 | -36.69 |
| 64 | 400 | 20 | -3.016 | -1.625 | 1.0066 | -41.35 | -37.18 |
| 64 | 800 | 20 | -3.028 | -1.633 | 1.0066 | -41.62 | -37.47 |
| 128 | 100 | 20 | -2.933 | -1.559 | 1.0066 | -39.90 | -36.45 |
| 128 | 200 | 20 | -2.974 | -1.591 | 1.0065 | -40.93 | -37.52 |
| 128 | 400 | 20 | -2.997 | -1.607 | 1.0065 | -41.46 | -38.06 |
| 256 | 100 | 20 | -2.935 | -1.559 | 1.0066 | -39.87 | -36.37 |
| 256 | 200 | 20 | -2.976 | -1.589 | 1.0066 | -40.91 | -37.45 |

Across an `8×` time-step refinement (`100 -> 800` steps/cycle) and `4×` grid refinement (`N = 64 -> 256`), `TEM_only` stays tightly within **`-2.93%` to `-3.04%`** and `coupled_TEM_plus_RMP` within **`-1.56%` to `-1.63%`**.

### Regime Dependence Over $(D_0, s_{\mathrm{RMP}})$ (`tol = 1e-12`, full archive in [`data/round2_scans_pc3143.json`](data/round2_scans_pc3143.json))

Because the sign of RMP's effect on the pulsing penalty depends on whether **threshold shifting** or **linear shunting** dominates, we ran a 30-cell 2D scan over background diffusivity $D_0 \in \{0.05, 0.10, 0.15, 0.25, 0.40\}\text{ m}^2/\text{s}$ and RMP amplitude multiplier $s_{\mathrm{RMP}} \in \{0, 0.1, 0.2, 0.5, 1.0, 2.0\}$ ($D_{\mathrm{top}} = 0.5\,s_{\mathrm{RMP}}$, $D_{\mathrm{foot}} = 2.0\,s_{\mathrm{RMP}}$, run to exact periodic steady state `out/pel = 1.00000` with `60–142` cycles, `0` nonconverged steps, `max_newton_res <= 9.999e-13`). Each cell reports `pulsing Δn_ped (%)` and the ratio relative to `s_RMP = 0` (`TEM_only`) at the same $D_0$:

| $D_0$ ($\text{m}^2/\text{s}$) | `s_RMP = 0` (`TEM_only`) | `0.1` | `0.2` | `0.5` | `1.0` | `2.0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | -1.249 (`1.00×`) | -2.285 (`1.83×`) | -2.829 (`2.27×`) | **-3.082 (`2.47×`)** | -2.499 (`2.00×`) | -1.766 (`1.41×`) |
| 0.10 | -1.508 (`1.00×`) | -2.559 (`1.70×`) | -2.955 (`1.96×`) | -3.025 (`2.01×`) | **-2.285 (`1.51×`)** | -1.457 (`0.97×`) |
| 0.15 | -1.993 (`1.00×`) | -2.881 (`1.45×`) | -3.082 (`1.55×`) | -2.906 (`1.46×`) | -2.083 (`1.04×`) | -1.163 (`0.58×`) |
| 0.25 | -2.993 (`1.00×`) | -3.385 (`1.13×`) | **-3.276 (`1.09×`)** | -2.379 (`0.80×`) | **-1.563 (`0.52×`)** | -0.782 (`0.26×`) |
| 0.40 | -3.289 (`1.00×`) | -2.617 (`0.80×`) | -2.154 (`0.66×`) | -1.416 (`0.43×`) | -0.888 (`0.27×`) | -0.471 (`0.14×`) |

Two clear regimes emerge *(Revision 2 correction)*:
- **Threshold-shifting amplification (`ratio > 1`):** At lower background $D_0 \le 0.15\text{ m}^2/\text{s}$ or weaker RMPs ($s_{\mathrm{RMP}} = 0.1\text{–}0.2$ at $D_0 = 0.25$), RMPs amplify the pulsing penalty — including **`D_0 = 0.10, s_RMP = 1.0`** (`-1.508% -> -2.285%`, **`1.51×`**) and **`D_0 = 0.25, s_RMP = 0.2`** (`-2.993% -> -3.276%`, **`1.09×`**), peaking at `2.47×` (`D_0 = 0.05, s_RMP = 0.5`).
- **Linear-shunting attenuation (`ratio < 1`):** At stronger RMPs or higher $D_0$ (including the reference case **`D_0 = 0.25, s_RMP = 1.0`**, **`0.52×`**, and all $s_{\mathrm{RMP}} > 0$ at $D_0 = 0.40$), linear $D_{\mathrm{RMP}}$ carries most of the transient pellet flux and dilutes `D_TEM / D_tot`, attenuating the pulsing penalty down to `0.14×`. Tamper test `T10` guards against claiming either sign holds universally.

Key quantitative findings (directly answering `PC-3143`):

1. **Exact linear equivalence (Theorem 1):** At periodic steady state (`60` cycles, `out_over_pel_cyc = 1.0000`), both `baseline_D0` and `RMP_only` give identical cycle-averaged pedestal and core densities under pulsed vs continuous fueling (`0.000%` on both).
2. **Convexity penalty and regime-dependent RMP effect (Theorem 2):** Both nonlinear cases exhibit strict pulsing pedestal penalties at every $(D_0, s_{\mathrm{RMP}})$ tested. At the **reference coefficients only** (`D_0 = 0.25`, `s_RMP = 1.0`), `TEM_only` drops $n_{\mathrm{ped}}(\rho = 0.90)$ by **`-2.993%`** (`-4.339%` core) and `coupled_TEM_plus_RMP` drops it by **`-1.563%`** (`-2.951%` core, ratio **`0.52×`**): at $\rho = 0.93$, RMPs silence continuous TEM (`mean R/L_n = 2.387 < 4.0`, `D_TEM = 0.000`, matching `RMP_only` continuous `n_ped = 4.9587`), while linear RMP diffusion reduces `max R/L_n` in $\rho \ge 0.82$ (`6.752` vs `7.318`), halves pulsed mean `D_TEM` (`0.052` vs `0.104`), and reduces peak `D_TEM / D_tot` (`0.547` vs `0.823`). This `0.52×` attenuation does **not** hold generally — lowering $D_0$ or $s_{\mathrm{RMP}}$ reverses the ordering into amplification up to `2.47×` (table above).
3. **Dynamic range & sampling requirement:** At the reference point under pulsed shallow pellets, $\Gamma_{\mathrm{sep}}(t)$ swings **`21.2×`** in `TEM_only` (`0.0452` to `0.9574 × 10^20 m^-2 s^-1`) and **`24.5×`** in `coupled_TEM_plus_RMP` (`0.0354` to `0.8685 × 10^20 m^-2 s^-1`), and naive 4-phase stroboscopic sampling (`M = 4`) biases the cycle average by **`-39.78%`** (`TEM_only`) and **`-35.58%`** (`coupled_TEM_plus_RMP`). Accurate experimental comparison with time-resolved particle balance therefore requires resolving the ablation transient (`dt << sigma_t`).
4. **Conservation & nonlinear convergence:** At `N = 64, steps = 100, cycles = 60`, every time step satisfies `||R||_inf / scale < 1.00e-12` (pulsed max `9.979e-13`, continuous max `9.998e-13`), relative cycle balance `<= 2.713e-13`, and max instantaneous integral-balance residual at $\rho = 0.93$ `<= 3.311e-12` (scaling as `O(tol / dt)` under finer time steps; see archive).

*Model note:* These ITER runs isolate pure pellet fueling (`S_gas = S_NBI = 0`) with illustrative coefficients (`D_0 = 0.25 m^2/s`, `D_tem0 = 0.35`, `RLn_crit = 4.0`, `D_top = 0.5`, `D_foot = 2.0 m^2/s` at reference); they illustrate the qualitative competition between threshold-shifting and linear-shunting mechanisms rather than quantifying universal scaling laws or a calibrated full-device ITER prediction (cf. Valovič et al. 2018 empirical AUG pump-out refueling scaling $\Phi_{\mathrm{pel}} \sim 0.07\,P_{\mathrm{aux}}/T_{i,\mathrm{ped}}$, cited as Eq. (4) in Yoshida et al. 2025).

---

## 5. Forensic Audit of the Archived `PC-3143` `fam18` Prototype (`solve.cpp`)

**Lineage disclosure:** The archived prototype `solve.cpp` (6,004 B, SHA-256 `eb9117c3be7b989bfe373b042ef57ac9814f60a81a3755320133a23330f0ece7`) belongs to the shared `fam18` `edge()` family: `r.pc == 3143` (`pellet`, audited here), `r.pc == 3144` (`trace`, sibling submission `#7446`), and `else` (`PC-3149`, accepted physical revision `#5243`). Raw 226.76 MB shards (`results_0.json`–`results_3.json`, 4,096 realizations = 8 cases × 512 reps) are not redistributed; SHA-256 hashes and exact per-case statistics are in [`data/surrogate_audit_pc3143.json`](data/surrogate_audit_pc3143.json).

Concrete defects/limitations identified:

1. **Systematic positive mass-balance bias (`+2.314e-13` to `+2.319e-13`, 0 negative in 4,096/4,096 runs):** Diagnosed by C++ IEEE-754 double vs Kahan vs `long double` ablation on case 0 rep 0: uncompensated `src += dt*s*dx` loses `+2.318e-13` over `2.048e6` cell-step updates (minus `+6.0e-15` in `sink`). Kahan summation on the identical trajectory lowers the residual to `-1.11e-16` (`~2,000×` reduction).
2. **Stroboscopic `M = 4` frame aliasing:** `n = 32000`, period `4000`, frame stride `1000` saves only phases `{0.24975, 0.49975, 0.74975, 0.99975}`, missing `99.298%` of the pulse mean centered at `phase = 0.15` (`width = 0.04`) and biasing face-64 frame averages vs `meanFlux[64]` by `+1.106%` to `+6.763%` across cases 0–7.
3. **Half-cell shifted ghost-cell BC + first-order upwind:** `right = 0.2` at `i = N` places the Dirichlet value at `x = 1 + dx/2` (effective Robin BC $f(1) + \frac{\Delta x}{2}f'(1) = 0.2$, ignored by upwind `V>=0 ? left : right`), causing `128.6×` larger `L2` error than Scharfetter–Gummel exact Dirichlet at `N = 64` (Theorem 4).
4. **Explicit Euler grid-refinement instability:** Safe at `N = 64` (`2r + c <= 0.39969`, realized `<= 0.1362`, `0/4096` negative-density runs), but unstable at `N = 128` with fixed `dt = 0.0004` (`2r + c = 1.59721 > 1`).
5. **Discrete OU innovation rounding:** `fluct = 0.99*fluct + 0.141067*G()` truncates $\sqrt{1 - 0.99^2} = 0.1410673598$, giving a stationary variance deficit of `5.101e-06` and spatially uniform fluctuations across all 64 faces.
6. **Unassigned face-0 outputs & dead variables:** Loop `for (int i = 1; i <= N; i++)` leaves `Dlast[0] = Vlast[0] = meanFlux[0] = 0.0` in `4,096/4,096` runs; `sum` and `torque` are unused; `r.small` runs only `n = 1000` (one quarter pellet cycle).
7. **Common random numbers (CRN) coupling:** `rng(1000003ULL*n + r)` omits `c`, so `amp` is identical across all 8 cases for a given `rep` (mean `1.014911`, std `0.177232`, $+1.95\sigma$ vs $\mathbb{E}[\mathrm{amp}] = 1.0$).
8. **Net pedestal pump-out at `b = 1`:** Dimensionless coefficients are uncalibrated, gradient stiffness caps at `min(2, ...)`, and cases `c = 5, 6, 7` (`b = 1, a >= 1`) yield `sink/src = 1.0293–1.0624 > 1`, draining the pre-pellet pedestal over 8 pellet cycles.

---

## 6. Open Limitations

- No full-$f$ global electromagnetic gyrokinetic turbulence simulations (required to capture $\sim 10\rho_i$ pellet-cloud correlation lengths, Garzotti et al. 2014).
- No dynamic 3D MHD plasma response coupled self-consistently to pellet ablation/plasmoid drift or transient ELM triggering (Valovič et al. 2020).
- MAST `#24743` contains an ELM burst during `316–321 ms`, DIII-D Hu et al. (2019) shots are no-pellet RMP baselines, and ITER Fig. 5 profiles are from Polevoi et al. modeling rather than reactor measurements; a single discharge dataset combining high-resolution post-pellet profiles with sustained RMP ELM suppression remains needed.

---

## 7. References (All 15 DOIs Verified via Crossref API)

**Primary sources opened in full text/figures:**
1. M. Yoshida et al., *Nucl. Fusion* **65**, 033001 (2025), [`doi:10.1088/1741-4326/ad8ced`](https://doi.org/10.1088/1741-4326/ad8ced) (Sec. 2.4.3.3, pp. 15–16; Fig. 5, p. 14).
2. L. Garzotti et al., *Plasma Phys. Control. Fusion* **56**, 035004 (2014), [`doi:10.1088/0741-3335/56/3/035004`](https://doi.org/10.1088/0741-3335/56/3/035004), [`arXiv:1403.6005`](https://arxiv.org/abs/1403.6005) (LaTeX Table 1; `fig2ter.epsi`, `integrals_ter.epsi`).
3. Q. M. Hu et al., *Phys. Plasmas* **26**, 120702 (2019), [`doi:10.1063/1.5134767`](https://doi.org/10.1063/1.5134767), [`arXiv:1910.13959`](https://arxiv.org/abs/1910.13959) (Figs. 4–5a).

**Additional context citations (metadata verified via Crossref; abstracts/citations read via refs 1–3):**
4. Q. M. Hu et al., *Phys. Rev. Lett.* **125**, 045001 (2020), [`doi:10.1103/PhysRevLett.125.045001`](https://doi.org/10.1103/PhysRevLett.125.045001), [`arXiv:1912.06555`](https://arxiv.org/abs/1912.06555).
5. M. Valovič et al., *Plasma Phys. Control. Fusion* **60**, 085013 (2018), [`doi:10.1088/1361-6587/aacac3`](https://doi.org/10.1088/1361-6587/aacac3).
6. M. Valovič et al., *Nucl. Fusion* **60**, 054006 (2020), [`doi:10.1088/1741-4326/ab826b`](https://doi.org/10.1088/1741-4326/ab826b).
7. M. Valovič et al., *Nucl. Fusion* **55**, 013011 (2015), [`doi:10.1088/0029-5515/55/1/013011`](https://doi.org/10.1088/0029-5515/55/1/013011).
8. M. Valovič et al., *Plasma Phys. Control. Fusion* **55**, 025009 (2013), [`doi:10.1088/0741-3335/55/2/025009`](https://doi.org/10.1088/0741-3335/55/2/025009).
9. M. Valovič et al., *Nucl. Fusion* **48**, 075006 (2008), [`doi:10.1088/0029-5515/48/7/075006`](https://doi.org/10.1088/0029-5515/48/7/075006).
10. C. Angioni, P. T. Lang, and P. Manas, *Nucl. Fusion* **57**, 116053 (2017), [`doi:10.1088/1741-4326/aa8006`](https://doi.org/10.1088/1741-4326/aa8006).
11. A. Polevoi et al., *Nucl. Fusion* **57**, 022014 (2017), [`doi:10.1088/0029-5515/57/2/022014`](https://doi.org/10.1088/0029-5515/57/2/022014).
12. L. Garzotti et al., *Nucl. Fusion* **52**, 013002 (2012), [`doi:10.1088/0029-5515/52/1/013002`](https://doi.org/10.1088/0029-5515/52/1/013002).
13. T. E. Evans et al., *Nucl. Fusion* **48**, 024002 (2008), [`doi:10.1088/0029-5515/48/2/024002`](https://doi.org/10.1088/0029-5515/48/2/024002).
14. T. E. Evans et al., *Phys. Rev. Lett.* **92**, 235003 (2004), [`doi:10.1103/PhysRevLett.92.235003`](https://doi.org/10.1103/PhysRevLett.92.235003).
15. M. E. Fenstermacher et al., *Nucl. Fusion* **65**, 053001 (2025), [`doi:10.1088/1741-4326/adb1f3`](https://doi.org/10.1088/1741-4326/adb1f3).

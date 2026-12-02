# Computer-Assisted Enclosure, Weighted-$L^2$ Stability, and Nonlinear Blowup for Half-Plane 1D-gSQG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634322.svg)](https://doi.org/10.5281/zenodo.24634322)

**Preprint. Not peer reviewed.**

Companion code, verified interval-arithmetic certificates, and Lean 4 formalization modules for the manuscript:

> B. Sanchez, *Computer-Assisted Enclosure, Weighted-$L^2$ Stability, and Nonlinear Blowup for Half-Plane 1D-gSQG* (2026, release `v3.0.0`).

Existence of self-similar profiles for the half-plane 1D-gSQG reduction, for every $\alpha \in (0, 1/2)$, is due to Hou, Qin, Sire, and Wu (arXiv:2603.11301). This repository supplies a computer-assisted enclosure with explicit constants at $\alpha = 1/4$, weighted-$L^2$ continuum spectral stability, and a quantitative nonlinear finite-time blowup closure on odd $H^4_w$ perturbations; it does not show that the enclosed profile is the one constructed there, and the nonlinear blowup theorem assumes standard local well-posedness and $H^4_w$ continuation controlled by the $H^3_w$ norm.

## Overview of Results

1. **Pointwise Profile Existence and Enclosure at $\alpha = 1/4$ (60-digit interval arithmetic):**
   A five-panel physical-$x$ Newton–Kantorovich radii-polynomial proof (`certs/a025_multipanel_cap.json`, Theorem 3.2) establishes a unique smooth odd self-similar profile in the unweighted $\ell^1(\mathbb{N}_0)^5 \times \mathbb{R}^2$ ball $B_r(\bar z)$ for all $r \in [1.2 \times 10^{-12},\, 1.8 \times 10^{-9}]$, with $Y \le 1.1441 \times 10^{-13}$, $Z_0 \le 0.01567$, $Z_1 \le 0.73885$, $Z \le 0.754494 < 1$, and $Z_2 \le 5.5977 \times 10^7$. Certified 12-digit parameter enclosures:
   - $p^* \in [0.8776725788153815,\, 0.8776725788177817]$,
   - $\tilde c_\ell^* \in [2.6477961495914619,\, 2.6477961496082881]$,
   - $\tilde c_\theta^* \in [0.3238980747957309,\, 0.3238980748041441]$.

2. **Certified $\alpha$-Box (60-digit interval arithmetic):**
   Uniform five-panel radii-polynomial enclosure (`certs/a025_box_continuation_cert.json`, Theorem 3.3) across the small parameter box $\alpha \in [0.24994999,\, 0.24995001]$, which lies near but does not contain $\alpha = 1/4$, with $Y \le 1.7945 \times 10^{-9}$, $Z \le 0.782429 < 1$, and $S(r) < 1$ on $[1.38 \times 10^{-8},\, 5.55 \times 10^{-8}]$. (Remaining infinite-dimensional discretization gaps for Part I are tracked explicitly in `lean/REDUCTION_STATUS.md`.)

3. **Coupled Finite-Galerkin Stability ($N = 400$, $\beta_w = 31/25$, 60-digit interval arithmetic + Rump IEEE-754):**
   Uniform transfer across the certified profile ball $B_{1.2 \times 10^{-12}}(\bar z)$ (`certs/coupled_a025_profile_stability_cert.json`, Theorem 4.3), yielding $\|\delta L_{\mathrm{gal}}(z^*)\|_2 \le 7.349 \times 10^{-6}$, $\operatorname{sym}_{\max}(A_0(z^*)) \le -0.161992$, $\operatorname{sym}_{\max}(A_1(z^*)) \le -0.094352$, and deflated resolvent bounds $\|R(z^*)\|_2 \le 53.99$ at $z_0 = -0.035$ and $\le 59.92$ at $z = -0.035 + 0.12i$.

4. **Continuum Weighted-$L^2$ Spectral Stability and Morse Index Zero (`certs/part2_unconditional_morse0_cert.json`, Theorem 4.6):**
   Using the unitary characteristic coordinate $\tau(x) = (\tilde c_\theta^*)^{-1}\ln\Theta(x)$ and the resolvent-preconditioned Fredholm operator $T(z) = (z - A_0)^{-1} K_{\mathrm{def}}$ ($P = 69$, $p_{\max} = 18$, $N = 1311$, $\tau \in [-46, 22]$, $x \in [3.38 \times 10^{-7},\, 9.67 \times 10^{25}]$), we verify:
   - **Piece 1 (40-digit interval Plancherel outer closure + auxiliary smooth norms):** $\|W_0 T(z) W_0^{-1}\|_{L^2 \to L^2} \le \Phi_W(20.0) \le 0.9295 < 1$ for all $\operatorname{Re} z \ge -0.035$, $|z + 0.035| \ge R_c^* = 20.0$.
   - **Piece 2 (Uniform continuous-contour Legendre–Poincaré Block-Schur closure):** Adaptive covering of the closed semicircular contour ($424$ vertical half-contour segments, $25$ arc half-contour segments) with strict Lipschitz segment contraction ($\max c_{\mathrm{seg}}^{\mathrm{vert}} \le 0.6474 < 1$, $\max c_{\mathrm{seg}}^{\mathrm{arc}} \le 0.3047 < 1$), uniform segment-interior resolvent bound $\sup_{\Gamma_{\mathrm{vert}}} \|(I_N - T_{NN})^{-1}\|_2 \le 14.811$ ($\le 12.925$ at nodes), uniform continuum Block-Schur contraction $\sup_{\Gamma_{\mathrm{vert}}} \rho_{\mathrm{Schur}}^{\mathrm{cont}}(z) \le 0.9495 < 1$ ($\le 0.8249$ at nodes), and $\sup_{\Gamma_{\mathrm{vert}}} \|T_{\perp\perp}\| \le 0.8181 < 1$.
   - **Piece 3 (Complex-interval Krawczyk–Bernstein holomorphy + Rump–LU winding):** $1{,}294$ Krawczyk arcs verified at $\rho = 1.25$ ($n_q = 104, n_{q,u} = 96, n_{q,\mathrm{sub}} = 88$), total matrix error $\varepsilon_{\mathrm{tot}} \le 2.307 \times 10^{-6}$ (including profile-ball perturbation budget $\varepsilon_{\mathrm{prof}} \le 1.297 \times 10^{-7}$), and 50-digit telescoping winding enclosure $\operatorname{wind}_\Gamma \in [-1.286 \times 10^{-2},\, +1.286 \times 10^{-2}]$ (`winding_count = 0`).
   - **TCB note (Section 6 of the manuscript):** Global profile bounds on $[0,\infty]$, the Plancherel quarter-circle supremum, complex Krawczyk holomorphy, Rump midpoint–radius matrix rounding + verified inverse, and 50-digit LU determinant winding are interval/Rump-verified; auxiliary smooth-kernel HS/Schur norms ($900$-point `float64` grid with `1.05` margin), Bernstein kernel/Volterra magnitude prefactors, $\varepsilon_{\mathrm{prof}}$ constant envelopes, and fallback `scipy.linalg.svd` spectral norms remain floating-point auxiliaries documented explicitly in Section 6.
   - The earlier v1.0 hybrid continuum certificate (`certs/part2_continuum_morse0_cert.json`) is retained for archival reproducibility.

5. **Unweighted-$L^2$ Plancherel–Lyapunov Coercivity and Rank-2 Woodbury Riesz Projections (`certs/part2_lyapunov_riesz_cert.json`, Theorem 5.1, tier `interval_cap_with_float64_auxiliaries`):**
   Propagating five-panel 40/60-digit interval enclosures across the full profile ball $B_{1.2\times 10^{-12}}(\bar z)$ (together with the Part-II auxiliary mechanisms and upstream midpoint eigenvalue count $N_{\mathrm{un}} = 2$), `scripts/certify_part2_lyapunov_riesz.py` verifies:
   - Global unweighted-$L^2$ deflated resolvent bound $\sup_{\operatorname{Re} z \ge -0.035} \|(z - L_{\mathrm{def}}^*)^{-1}\|_{L^2 \to L^2} \le 1050.5508$ ($\Phi_W^{\mathrm{ball}}(20.0) \le 0.930042 < 1$, $\max \rho_{\mathrm{ball}} \le 0.074862 < 1$),
   - Global half-plane Weinstein–Aronszajn winding $\operatorname{wind}(\det S^*) \in [1.6475,\, 2.3525]$ (`count = 2` across $664$ contour segments) and simple isolated Riesz projections on $\Gamma_1 = \{1.0 + 0.35 e^{i\theta}\}$ ($76$ half-arcs, $\operatorname{wind}_{\Gamma_1} \in [0.9865, 1.0135]$, $\psi_1^* \le 24.7498$) and $\Gamma_0 = \{0.02 + 0.05 e^{i\theta}\}$ ($219$ half-arcs, $\operatorname{wind}_{\Gamma_0} \in [0.6872, 1.3128]$, $\psi_0^* \le 67.4698$, $\psi_{\mathrm{sum}}^* \le 92.2195$),
   - Frequency-split Plancherel–Lyapunov energy ($\beta_{\mathrm{lyap}} = 0.03$, $799$ adaptive segments on $[0, 60]$ plus Piece-1 analytic tail) with $c_P^* \|h\|_{L^2}^2 \le E_P(h) \le C_P^* \|h\|_{L^2}^2$, $C_P^* \le 327950.85$, $c_P^* \ge 0.052529$ (from `D2_inf_ub <= 1.3992` in `part2_lyapunov_riesz_cert.json`), and $K_{\mathrm{nl}}$ unweighted-$L^2$ bound $\|K_{\mathrm{nl}}^*\|_{L^2 \to L^2} \le 8.089438$.

6. **Five-Panel $C^4$ Cascade, Level-3 Dissipativity, Nonlinear Bootstrap, and Quantitative 2D IFT (`certs/part3_nonlinear_blowup_cert.json`, `certs/skeptic_part3_nonlinear_blowup.json`, Theorem 5.5, tier `interval_cap_with_part2_auxiliaries`):**
   Executing in pure 50-digit `mpmath.iv` interval arithmetic (consuming Theorem 5.1 constants from `certs/part2_lyapunov_riesz_cert.json`), `scripts/part3_c4_ball_5panel_iv.py` and `scripts/certify_part3_nonlinear_blowup.py` establish:
   - Five-panel $C^4$ ball cascade ($\sup |D_2^*| \le 0.96270$, sharpening coercivity to $c_P^* \ge 0.055053$) and Level-3 dissipativity $\gamma_3^* \ge 0.352563 > 0.34$, plus subcritical cutoff IBP absorption ($\varepsilon_3 \le 0.029651$, $\gamma_{3,\mathrm{eff}} \ge 0.322913 > 0.15$, $C_{32,\mathrm{lin}} \le 863382.48$),
   - Combined Plancherel–Lyapunov + Level-3 bootstrap at $\delta_{\mathrm{boot}} = 3.42164 \times 10^{-29}$ ($\kappa \in [2.015035\times 10^{-13}, 2.015036\times 10^{-13}]$, dissipation margin $\ge 0.007499 > 0$, modulation invertibility ratio $\le 4.0695 \times 10^{-20} < 0.5$, blowup modulation integral $\le 1.6398 \times 10^{-38} < 0.25$),
   - Quantitative 2D IFT on odd $H^4_w$ initial data $\|\eta_0\|_{H^4_w} \le \delta_{\mathrm{init}} = 7.49065 \times 10^{-39}$ on $B_{r_a}(0)$ ($r_a = 3.53473 \times 10^{-36}$, self-map ratio $\le 0.4001 < 1$, contraction factor $\le 5.5556 \times 10^{-29} < 0.5$, initial energy ratio $\le 0.4001 < 1$), yielding finite-time blowup $T^* \in (0,\infty)$ with self-similar profile $\Theta^*$ and decay exponent $p^*$.

7. **Lean 4 Formalization Modules (`lean/`):**
   - `lean/HqswHalfplaneCap/A025Backbone.lean` (Lean 4 `v4.29.0`, Mathlib, standard axioms `propext`, `Classical.choice`, `Quot.sound`): checks quadratic radii-polynomial convexity, self-similar parameter identities, Neumann/Block-Schur monotonicity, linear homotopy contraction, Part-III Lyapunov square completion and norm bound, and rational closure witnesses for Parts I–IIIb. Additional modules (`NKReductionMain.lean`, `A025Reduction.lean`, `ChebTail.lean`) formalize the infinite-dimensional $\ell^1$ reduction modulo hypotheses `(E1)`–`(E6)` and `(Q1)`–`(Q4)` in `lean/REDUCTION_STATUS.md`.
   - `lean/tail_lemma/` (pure Lean 4 `v4.29.0`, zero Mathlib, `Audit.lean` verifies all 35 theorems depend only on `[]` or `[propext]`): formalizes the algebraic Mellin-tail inversion, Fubini remainder, block-triangular preconditioner, and non-calculus radii-convexity lemmas with typed interfaces for the analytic calculus steps.

## Repository Layout

- `scripts/` — Certification scripts (`certify_part2_lyapunov_riesz.py`, `part3_c4_ball_5panel_iv.py`, `certify_part3_nonlinear_blowup.py`, etc.), zero-import standalone verifier (`verify_all.py`), cross-check scripts (`check_part2_unconditional_morse0.py`, `skeptic_part3_nonlinear_blowup.py`), and `gate.sh`.
- `certs/` — Archived JSON certificates (`a025_multipanel_cap.json`, `a025_box_continuation_cert.json`, `coupled_a025_profile_stability_cert.json`, `part2_unconditional_morse0_cert.json`, `part2_lyapunov_riesz_cert.json`, `part3_nonlinear_blowup_cert.json`, etc.), cross-check reports, and `SHA256SUMS.txt`.
- `lean/` — Lean 4 algebraic & closure backbone (`HqswHalfplaneCap/`), `REDUCTION_STATUS.md`, and pure Lean 4 core (`tail_lemma/`).
- `paper/` — LaTeX manuscript (`hqsw_halfplane_a025_cap.tex`) and compiled PDF (`v3.0.0`).
- `CITATION.cff`, `pyproject.toml`, `llms.txt` — Structured citation metadata, package metadata, and machine-readable theorem/artifact index.

## Reproduction

Requires Python 3.11+ with `numpy`, `scipy`, and `mpmath`.

```bash
# Run the fast deterministic verification gate (SHA-256 provenance, zero-import interval & winding checks, cross-check scripts)
bash scripts/gate.sh

# Run the standalone zero-import 60-digit interval & closure verifier directly
python3 scripts/verify_all.py

# Fast (~2s) read-only/spot-check verification of the Part-III C^4 5-panel cascade and nonlinear closure
python3 scripts/skeptic_part3_nonlinear_blowup.py --check-c4-only

# Full regeneration of Part IIIb nonlinear blowup certificate + skeptic cross-check (~4 min)
python3 scripts/certify_part3_nonlinear_blowup.py
python3 scripts/skeptic_part3_nonlinear_blowup.py

# Build the Lean 4 Part I-III closure backbone (Mathlib v4.29.0)
cd lean && lake build HqswHalfplaneCap.A025Backbone

# Build and audit the pure Lean 4 tail_lemma package (zero Mathlib)
cd lean/tail_lemma && lake build && lake env lean Audit.lean
```

## License

MIT License. See `LICENSE`.

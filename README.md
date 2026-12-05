# Computer-Assisted Enclosure and Weighted-$L^2$ Spectral Stability of a Half-Plane 1D-gSQG Self-Similar Profile, with a Small Parameter Box

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634322.svg)](https://doi.org/10.5281/zenodo.24634322)

**Preprint.**

**Revision note (2026-12-05):** the Part-I enclosure radius of 1.2e-12 stated in this version is under revision. A later independent check found the true zero lies outside that ball; a rebuilt certificate with a larger ball is in progress, and the downstream parts will be re-verified around it. A corrected version will follow.

Companion code, verified interval-arithmetic certificates, and Lean 4 formalization modules for the manuscript:

> B. Sanchez, *Computer-Assisted Enclosure and Weighted-$L^2$ Spectral Stability of a Half-Plane 1D-gSQG Self-Similar Profile, with a Small Parameter Box* (2026, release `v2.0.1`).

Existence of self-similar profiles for the half-plane 1D-gSQG reduction, for every $\alpha \in (0, 1/2)$, is due to Hou, Qin, Sire, and Wu (arXiv:2603.11301). This repository supplies a computer-assisted enclosure with explicit constants at $\alpha = 1/4$; it does not show that the enclosed profile is the one constructed there.

## Overview of Results

1. **Pointwise Profile Existence and Enclosure at $\alpha = 1/4$ (60-digit interval arithmetic):**
   A five-panel physical-$x$ Newton–Kantorovich radii-polynomial proof (`certs/a025_multipanel_cap.json`) establishes a unique smooth odd self-similar profile in the unweighted $\ell^1(\mathbb{N}_0)^5 \times \mathbb{R}^2$ ball $B_r(\bar z)$ for all $r \in [1.2 \times 10^{-12},\, 1.8 \times 10^{-9}]$, with $Y \le 1.145 \times 10^{-13}$, $Z_0 \le 0.01567$, $Z_1 \le 0.73885$, $Z \le 0.75450 < 1$, and $Z_2 \le 5.598 \times 10^7$. Certified 12-digit parameter enclosures:
   - $p \in [0.8776725788153815,\, 0.8776725788177816]$,
   - $\tilde c_\ell \in [2.6477961495914619,\, 2.6477961496082881]$,
   - $\tilde c_\theta \in [0.3238980747957309,\, 0.3238980748041441]$.

2. **Certified $\alpha$-Box (60-digit interval arithmetic):**
   Uniform five-panel radii-polynomial enclosure (`certs/a025_box_continuation_cert.json`) across the small parameter box $\alpha \in [0.24994999,\, 0.24995001]$, which lies near but does not contain $\alpha = 1/4$, with $Y \le 1.795 \times 10^{-9}$, $Z \le 0.78243 < 1$, and $S(r) < 1$ on $[1.38 \times 10^{-8},\, 5.55 \times 10^{-8}]$.

3. **Coupled Finite-Galerkin Stability ($N = 400$, $\beta_w = 31/25$, 60-digit interval arithmetic + Rump IEEE-754):**
   Uniform transfer across the certified profile ball $B_{1.2 \times 10^{-12}}(\bar z)$ (`certs/coupled_a025_profile_stability_cert.json`), yielding $\|\delta L_{\mathrm{gal}}(z^*)\|_2 \le 7.349 \times 10^{-6}$, $\operatorname{sym}_{\max}(A_0(z^*)) \le -0.161992$, $\operatorname{sym}_{\max}(A_1(z^*)) \le -0.094352$, and deflated resolvent bounds $\|R(z^*)\|_2 \le 53.99$ at $z_0 = -0.035$ and $\le 59.92$ at $z = -0.035 + 0.12i$.

4. **Continuum Weighted-$L^2$ Spectral Stability and Morse Index Zero (`certs/part2_unconditional_morse0_cert.json`, Theorem 4.6):**
   Using the unitary characteristic coordinate $\tau(x) = \tilde c_\theta^{-1}\ln\Theta(x)$ and the resolvent-preconditioned Fredholm operator $T(z) = (z - A_0)^{-1} K_{\mathrm{def}}$ ($P = 69$, $p_{\max} = 18$, $N = 1311$, $\tau \in [-46, 22]$, $x \in [3.38 \times 10^{-7},\, 9.67 \times 10^{25}]$), we verify:
   - **Piece 1 (40-digit interval Plancherel outer closure + auxiliary smooth norms):** $\|W_0 T(z) W_0^{-1}\|_{L^2 \to L^2} \le \Phi_W(20.0) \le 0.9295 < 1$ for all $\operatorname{Re} z \ge -0.035$, $|z + 0.035| \ge R_c^* = 20.0$.
   - **Piece 2 (Uniform continuous-contour Legendre–Poincaré Block-Schur closure):** Adaptive covering of the closed semicircular contour ($424$ vertical half-contour segments, $25$ arc half-contour segments) with strict Lipschitz segment contraction ($\max c_{\mathrm{seg}}^{\mathrm{vert}} \le 0.6474 < 1$, $\max c_{\mathrm{seg}}^{\mathrm{arc}} \le 0.3047 < 1$), uniform segment-interior resolvent bound $\sup_{\Gamma_{\mathrm{vert}}} \|(I_N - T_{NN})^{-1}\|_2 \le 14.811$ ($\le 12.925$ at nodes), uniform continuum Block-Schur contraction $\sup_{\Gamma_{\mathrm{vert}}} \rho_{\mathrm{Schur}}^{\mathrm{cont}}(z) \le 0.9495 < 1$ ($\le 0.8249$ at nodes), and $\sup_{\Gamma_{\mathrm{vert}}} \|T_{\perp\perp}\| \le 0.8181 < 1$.
   - **Piece 3 (Complex-interval Krawczyk–Bernstein holomorphy + Rump–LU winding):** $1{,}294$ Krawczyk arcs verified at $\rho = 1.25$ ($n_q = 104, n_{q,u} = 96, n_{q,\mathrm{sub}} = 88$), total matrix error $\varepsilon_{\mathrm{tot}} \le 2.307 \times 10^{-6}$ (including profile-ball perturbation budget $\varepsilon_{\mathrm{prof}} \le 1.297 \times 10^{-7}$), and 50-digit telescoping winding enclosure $\operatorname{wind}_\Gamma \in [-1.286 \times 10^{-2},\, +1.286 \times 10^{-2}]$ (`winding_count = 0`).
   - **TCB note (Section 5 of the manuscript):** Global profile bounds on $[0,\infty]$, the Plancherel quarter-circle supremum, complex Krawczyk holomorphy, Rump midpoint–radius matrix rounding + verified inverse, and 50-digit LU determinant winding are interval/Rump-verified; auxiliary smooth-kernel HS/Schur norms ($900$-point `float64` grid with `1.05` margin), Bernstein kernel/Volterra magnitude prefactors, $\varepsilon_{\mathrm{prof}}$ constant envelopes, and fallback `scipy.linalg.svd` spectral norms remain floating-point auxiliaries documented explicitly in Section 5.
   - The earlier v1.0 hybrid continuum certificate (`certs/part2_continuum_morse0_cert.json`) is retained for archival reproducibility.

5. **Lean 4 Formalization Modules (`lean/`):**
   - `lean/HqswHalfplaneCap/A025Backbone.lean` (Lean 4 `v4.29.0`, Mathlib, standard axioms `propext`, `Classical.choice`, `Quot.sound`): checks quadratic radii-polynomial convexity, self-similar parameter identities, Neumann/Block-Schur monotonicity, linear homotopy contraction, and rational endpoint witnesses.
   - `lean/tail_lemma/` (pure Lean 4 `v4.29.0`, zero Mathlib, `Audit.lean` verifies all 35 theorems depend only on `[]` or `[propext]`): formalizes the algebraic Mellin-tail inversion, Fubini remainder, block-triangular preconditioner, and non-calculus radii-convexity lemmas with typed interfaces for the analytic calculus steps.

## Repository Layout

- `scripts/` — Self-contained certification scripts, zero-import standalone verifier (`verify_all.py`), cross-check scripts, and `gate.sh`.
- `certs/` — Archived JSON certificates, verification reports, and `SHA256SUMS.txt`.
- `lean/` — Lean 4 algebraic backbone (`HqswHalfplaneCap/A025Backbone.lean`) and pure Lean 4 core (`tail_lemma/`).
- `paper/` — LaTeX manuscript (`hqsw_halfplane_a025_cap.tex`) and compiled PDF (`v2.0.1`).
- `CITATION.cff`, `pyproject.toml`, `llms.txt` — Structured citation metadata, package metadata, and machine-readable theorem/artifact index.

## Reproduction

Requires Python 3.11+ with `numpy`, `scipy`, and `mpmath`.

```bash
# Run the fast deterministic verification gate (SHA-256 provenance, interval & winding checks)
bash scripts/gate.sh

# Regenerate the Part-II unconditional interval-CAP continuum Morse-0 certificate from scratch
python3 scripts/certify_part2_unconditional_morse0.py
python3 scripts/check_part2_unconditional_morse0.py

# Build and audit the pure Lean 4 tail_lemma package (zero Mathlib)
cd lean/tail_lemma && lake build && lake env lean Audit.lean
```

## License

MIT License. See `LICENSE`.

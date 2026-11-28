# Computer-Assisted Existence, Parameter Continuation, and Weighted-$L^2$ Spectral Stability of a Half-Plane 1D-gSQG Self-Similar Profile

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634322.svg)](https://doi.org/10.5281/zenodo.24634322)

**Preprint. Not peer reviewed.**

Companion code, verified certificates, and Lean 4 algebraic backbone for the manuscript:

> B. Sanchez, *Computer-Assisted Existence, Parameter Continuation, and Weighted-$L^2$ Spectral Stability of a Half-Plane 1D-gSQG Self-Similar Profile* (2026).

## Overview of Results

1. **Pointwise Profile Existence and Enclosure at $\alpha = 1/4$ (60-digit interval arithmetic):**
   A five-panel physical-$x$ Newton–Kantorovich radii-polynomial proof (`certs/a025_multipanel_cap.json`) establishes a unique smooth odd self-similar profile in the unweighted $\ell^1(\mathbb{N}_0)^5 \times \mathbb{R}^2$ ball $B_r(\bar z)$ for all $r \in [1.2 \times 10^{-12},\, 1.8 \times 10^{-9}]$, with $Y \le 1.145 \times 10^{-13}$, $Z_0 \le 0.01567$, $Z_1 \le 0.73885$, $Z \le 0.75450 < 1$, and $Z_2 \le 5.598 \times 10^7$. Certified 12-digit parameter enclosures:
   - $p \in [0.8776725788153815,\, 0.8776725788177816]$,
   - $\tilde c_\ell \in [2.6477961495914619,\, 2.6477961496082881]$,
   - $\tilde c_\theta \in [0.3238980747957309,\, 0.3238980748041441]$.

2. **Certified $\alpha$-Interval Continuation Box (60-digit interval arithmetic):**
   Uniform five-panel radii-polynomial enclosure (`certs/a025_box_continuation_cert.json`) across $\alpha \in [0.24994999,\, 0.24995001]$ with $Y \le 1.795 \times 10^{-9}$, $Z \le 0.78243 < 1$, and $S(r) < 1$ on $[1.38 \times 10^{-8},\, 5.55 \times 10^{-8}]$.

3. **Coupled Finite-Galerkin Stability ($N = 400$, $\beta_w = 31/25$, 60-digit interval arithmetic + Rump IEEE-754):**
   Unconditional transfer across the certified profile ball $B_{1.2 \times 10^{-12}}(\bar z)$ (`certs/coupled_a025_profile_stability_cert.json`), yielding $\|\delta L_{\mathrm{gal}}(z^*)\|_2 \le 7.349 \times 10^{-6}$, $\operatorname{sym}_{\max}(A_0(z^*)) \le -0.161992$, $\operatorname{sym}_{\max}(A_1(z^*)) \le -0.094352$, and deflated resolvent bounds $\|R(z^*)\|_2 \le 53.99$ at $z_0 = -0.035$ and $\le 59.92$ at $z = -0.035 + 0.12i$.

4. **Hybrid Continuum Weighted-$L^2$ Spectral Stability and Morse-0 Winding (`certs/part2_continuum_morse0_cert.json`, Proposition 4.5):**
   Using the unitary characteristic coordinate $\tau(x) = \tilde c_\theta^{-1}\ln\Theta(x)$ and the resolvent-preconditioned Fredholm operator $T(z) = (z - A_0)^{-1} K_{\mathrm{def}}$ ($P = 76$, $p_{\max} = 27$, $N = 2128$, $\tau \in [-52, 10]$, $x \in [4.85 \times 10^{-8},\, 1.54 \times 10^{12}]$), we enclose the outer half-plane ($\|T(z)\| \le 0.8336$ for $\operatorname{Re} z \ge 6.0$ and $\|T(z)\| \le 0.8753$ for $|\operatorname{Im} z| \ge 85.0$), panel-weighted $H^{3/2}$ and local-dissipation continuum Block-Schur tail bounds ($\max \rho_{\mathrm{Schur}}^{\mathrm{cont}} \le 0.9492 < 1$, $\max \|T_{\perp\perp}\| \le 0.5108 < 1$), and 50-digit Rump–LU determinant winding $\operatorname{wind}_\Gamma \in [-4.113 \times 10^{-4},\, +4.113 \times 10^{-4}]$ (`winding_count = 0`) over 715 adaptive half-contour steps (1,430 full closed rectangle steps).

5. **Lean 4 Algebraic Backbone (`lean/HqswHalfplaneCap/A025Backbone.lean`):**
   Machine-checked in Lean 4 (`v4.29.0`, Mathlib, standard axioms `propext`, `Classical.choice`, `Quot.sound`) for the quadratic radii-polynomial convexity theorem, self-similar parameter identities, Neumann/Block-Schur monotonicity, linear homotopy contraction, and rational endpoint witnesses.

## Repository Layout

- `scripts/` — Self-contained certification scripts, standalone verification scripts, and `gate.sh`.
- `certs/` — Archived JSON certificates and verification reports.
- `lean/` — Standalone Lean 4 algebraic backbone (`HqswHalfplaneCap/A025Backbone.lean`).
- `paper/` — LaTeX manuscript (`hqsw_halfplane_a025_cap.tex`) and compiled PDF (`v1.0.2`).
- `CITATION.cff`, `pyproject.toml`, `llms.txt` — Structured citation metadata, package metadata, and machine-readable theorem/artifact index.

## Reproduction

Requires Python 3.11+ with `numpy`, `scipy`, and `mpmath`.

```bash
# Run the fast deterministic verification gate (SHA-256 provenance, interval & winding checks)
bash scripts/gate.sh

# Regenerate Part-II continuum Morse-0 certificate from scratch (~14 min on 4 CPU threads)
python3 scripts/certify_part2_continuum_morse0.py
python3 scripts/skeptic_part2_continuum_morse0.py
```

## License

MIT License. See `LICENSE`.

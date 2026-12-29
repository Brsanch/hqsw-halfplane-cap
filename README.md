# Continuum Spectral Closure and Nonlinear Blowup Stability for Half-Plane 1D-gSQG at α = 1/4

**Preprint.** Version 4.0.0 · December 28, 2026

Bryan Sanchez · Independent researcher · [ORCID](https://orcid.org/0009-0000-6080-5407)

[Preprint DOI 10.5281/zenodo.25736909](https://doi.org/10.5281/zenodo.25736909) · [Replay dataset DOI 10.5281/zenodo.25736924](https://doi.org/10.5281/zenodo.25736924)

[Manuscript](paper/hqsw_halfplane_a025_cap.pdf) · [Release files](https://github.com/Brsanch/hqsw-halfplane-cap/releases/tag/v4.0.0)

This version studies the stability of a self-similar profile for the half-plane 1D-gSQG equation at α = 1/4. Under the assumptions below, the slope at the origin becomes unbounded in finite time for sufficiently small odd perturbations.

The [previous preprint](https://doi.org/10.5281/zenodo.25614706) reported a radius of 3 × 10⁻²⁹ in Theorem 5.7. Here we use a different calculation and explicit hypotheses. We make no claim of a larger radius. The [v3 software](https://doi.org/10.5281/zenodo.25641682) remains available for reproducing that version. The earlier withdrawal of the 1.2 × 10⁻¹² enclosure, uniform parameter box and dependent claims in versions through 2.0.1 still applies.

## Scope and Explicit Conditional Hypotheses

Existence of a finite-time self-similar blowup profile for the half-plane 1D-gSQG reduction for every $\alpha \in (0, 1/2)$ is due to Hou, Qin, Sire, and Wu ([Theorem 1.2](https://doi.org/10.3934/dcds.2026111)). At $\alpha = 1/4$, around a repaired five-panel Chebyshev fixed-point center enclosed in an $\ell^1(\mathbb{N}_0)^5 \times \mathbb{R}^2$ ball of radius $r_{\mathrm{lo}} = 5.9 \times 10^{-15}$, this repository establishes weighted-$L^2$ continuum spectral stability, sharpened Plancherel--Lyapunov coercivity, and conditional codimension-zero nonlinear finite-time blowup stability **without any floating-point smooth-kernel norm grids or singular-value auxiliaries**.

All nonlinear and continuum conclusions are explicitly conditional on:
1. **Hypothesis 1 (Part-I discretization-to-continuum reduction `(E1)`--`(E6)` and $C^4$ profile regularity):** lifting the five-panel Newton--Kantorovich constants $(Y, Z_0, Z_1, Z_2)$ on $B_{5.9 \times 10^{-15}}(\bar z)$ to an odd positive classical solution $\Theta^* \in C^4([0,\infty))$ of the profile equation with $\Theta^*(0) = (\Theta^*)''(0^+) = (\Theta^*)^{(4)}(0^+) = 0$, $(\Theta^*)'(0) = 1$, bounded origin quotients $(\Theta^*)''/x, (\Theta^*)^{(4)}/x$ on $(0, 1/20]$, and algebraic tail decay $|(\Theta^*)^{(k)}(x)| = O(x^{1 - p^* - k})$ for $0 \le k \le 4$.
2. **Exact-profile symmetry-mode identification (Proposition 6.4):** $h_1 = w_2^{1/2}\eta_1''$ and $h_0 = w_2^{1/2}\eta_0''$ lie in $\operatorname{Dom}(L_u^*) = H^1(\mathbb{R})$ with $L_u^* h_1 = h_1$ and $L_u^* h_0 = 0$, giving exact solution-space Riesz biorthogonality on $B_{r_{\mathrm{lo}}}(\bar z) \subset B_{r_{\mathrm{ref}}}(\bar z_{\mathrm{join}})$.
3. **Hypothesis 2 (weighted-$H^4_w$ local well-posedness and continuation):** local existence, energy-differentiation regularity, and $H^3_w \Rightarrow H^4_w$ continuation in $H^4_w$ with canonical odd boundary gauge $\eta(0) = 0$, $\eta'(y) = -\int_y^\infty \eta''(s)\,ds$.
4. **Trusted Computing Base (Section 8):** directed-interval C++/MPFR and binary64 upstream Track-1 verification (including the $C^3$-joined reference trace construction, exterior composite bounds, $64$-dim surrogate homotopy, primary zero-producer-import spatial-Gram/$172$-vector audit, and pinned pointwise spatial residuals in the full upstream replay archive), pure $50/60$-digit `mpmath.iv` arithmetic in Part IIIb (zero `numpy`/`scipy`), and CPython 3.12 exact rational/integer arithmetic.

## Headline Certified Bounds (Conservatively Rounded Outward)

| Quantity | Track 1 Primary (spatial-Gram audited) | Track 1 Auxiliary (IIIa) | Guard / Threshold |
|---|---:|---:|---:|
| Part-I ball radius $r_{\mathrm{lo}}$ / uniqueness $r_{\mathrm{hi}}$ | $5.9 \times 10^{-15}$ / $9.6 \times 10^{-10}$ | $5.9 \times 10^{-15}$ / $9.6 \times 10^{-10}$ | $S(r_{\mathrm{lo}}), S(r_{\mathrm{hi}}) < 1$ |
| Revised exterior contraction $\Phi_W(19)$ | $\le 0.924472$ | $\le 0.924472$ | $< 0.95$ |
| Deflated winding / half-plane resolvent cap | $0$ / $\le 528.922$ (cap $529$) | $0$ / $\le 541.389$ (cap $542$) | $= 0$ / $< \infty$ |
| Undeflated counts $[R_{\mathrm{out}}, \Gamma_1, \Gamma_0]$ | $[2, 1, 1]$ ($R = 80$ and $19$) | $[2, 1, 1]$ ($R = 80$) | Exact |
| Riesz projection $\|P_s^*\|$ | $\le 37.8345$ | $\le 37.8407$ | $< \infty$ |
| Track-2 $[0, 19]$ vertical cross-check | $24{,}064$ edges, $1{,}538$ spans, $|\text{mid} - S_0| \le 1.49 \times 10^{-5}\text{ rad}$ | — | $9/9$ guards strict |
| Level-2 / Level-3 dissipativity ($D_2^*$, $\gamma_3^*$) | $\le -0.155370$, $\ge 0.352564$ | $\le -0.155370$, $\ge 0.352564$ | $< -0.15$, $> 0.34$ |
| Sharpened Plancherel--Lyapunov $c_P^*$, $C_P^*$ | $\ge 0.056942$, $\le 149{,}934.94$ | $\ge 0.056942$, $\le 126{,}734.95$ | $> 0$, $< \infty$ |
| Solution-space modulation $\|M_{\mathrm{mod}}(z^*)^{-1}\|_2$ | $\le 1.895010$ | $\le 1.895010$ | $< \infty$ |
| Nonlinear bootstrap radius $\delta_{\mathrm{boot}}$ | $\ge 5.05308 \times 10^{-28}$ | $\ge 5.97610 \times 10^{-28}$ | $> 0$ |
| 2D IFT parameter radius $r_a$ | $\ge 7.71463 \times 10^{-35}$ | $\ge 9.92386 \times 10^{-35}$ | $> 0$ |
| Initial $H^4_w$ blowup ball $\delta_{\mathrm{init}}$ | $\ge 4.42089 \times 10^{-37}$ | $\ge 5.68594 \times 10^{-37}$ | $> 0$ |
| Derived codimension ($n_{\mathrm{un}} - 2$) | $0$ (conditional) | $0$ (conditional) | $= 0$ |

## Prerequisites

- **Unified verification & Part-IIIb regeneration:** Python 3.12+ and `mpmath` (`>= 1.3.0`). The linear exact-rational verifier (`verify/verify_linear_closure.py`) requires only the Python 3.12 standard library.
- **Figure generation (optional):** `numpy` and `matplotlib`.
- **Manuscript compilation (optional):** `pdflatex` (TeX Live 2023+).

## Reproduction Commands

Set the single-thread environment before running Python. The release build also fixes the date used by Matplotlib and pdfTeX.

```bash
export PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1798509600 FORCE_SOURCE_DATE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The command `bash scripts/gate.sh` runs steps 1 and 2 together.

### 1. Run the unified zero-producer-import verifier (~1.2 s)

Re-proves from scratch a $>65$-digit Machin bracket for $\pi$, all five six-point cardinal stencil inequalities, degree-7 depth-6 de Casteljau Bernstein bounds, and the $>60$-digit exact-rational analytic $S_0$ phase; authenticates all 3 linear + 10 Part-IIIb files from single-read byte buffers against SHA-256 manifests and hard-pinned digests; independently recomputes all 60-digit `mpmath.iv` Part-IIIb Hardy/IBP/modulation/bootstrap/2D-IFT inequalities on the fixed public binary64 parameter tuple; and runs 50-digit 5-panel center $D_{2,w}$ and $D_{3,w}$ spot checks:

```bash
python3 -B verify/verify_all.py
```

(This fast verifier does **not** re-execute the multi-hour C++/MPFR Track-1 or parallel Track-2 sweeps from raw source; those upstream certificates are authenticated in `certs/upstream/`.)

### 2. Run the full fail-closed unit and mutation test suite (61 tests, ~9 s)

```bash
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Regenerate the Part-IIIb certificate from scratch (~6 min, 1 CPU)

Runs the pure $50/60$-digit `mpmath.iv` five-panel $C^4$ cascade, smooth-cutoff IBP, modulation Jacobian, bootstrap, and 2D IFT from `certs/upstream/` and reproduces `certs/part3_track1_nonlinear_blowup_cert.json` byte-for-byte (writing to a custom `--out` path leaves repository files untouched):

```bash
python3 -B scripts/certify_part3_track1_nonlinear_blowup.py --out "${TMPDIR:-/tmp}/part3b_regen_check.json"
diff -u certs/part3_track1_nonlinear_blowup_cert.json "${TMPDIR:-/tmp}/part3b_regen_check.json"
```

### 4. Regenerate publication figures and compile the manuscript

```bash
python3 -B scripts/generate_figures.py
cd paper && pdflatex -interaction=nonstopmode hqsw_halfplane_a025_cap.tex \
  && pdflatex -interaction=nonstopmode hqsw_halfplane_a025_cap.tex \
  && pdflatex -interaction=nonstopmode hqsw_halfplane_a025_cap.tex
```

## Repository Layout

- `paper/hqsw_halfplane_a025_cap.tex`, `paper/hqsw_halfplane_a025_cap.pdf`, `paper/figures/` — unified manuscript source, compiled PDF, and vector figures.
- `verify/verify_all.py`, `verify/verify_linear_closure.py`, `verify/verify_part3_track1.py` — zero-producer-import standalone verifiers.
- `scripts/` — pure-`mpmath.iv` Part-IIIb certifier (`part3_c4_ball_5panel_iv.py`, `certify_part3_track1_nonlinear_blowup.py`, helpers) and `generate_figures.py`.
- `certs/` — authenticated linear/Track-1/Track-2/Part-IIIb JSON certificates, `certs/upstream/` pinned inputs, `SHA256SUMS.txt`, and `SHA256SUMS-linear.txt`.
- `tests/` — 61 producer unit tests and fail-closed mutation tests (`test_verify_all.py`, `test_verify_linear_closure.py`, `test_part3_track1.py`).

## Replay dataset and limitations

The companion dataset supports a separate check of the primary spatial vectors and Gram matrices and a replay of the recorded Track 2 intervals and boundary contributions. Original raw probe files and the full upstream pipeline are outside its scope. The upstream SHA-256 in the certificates identifies the source archive. The public extract has SHA-256 `02796cc6da1b52cbbf38deca06ff47ef5ba7f187e1d91336233eb35213179177`.

The original global check returned `REJECTED`. The upstream bundle retains `conditional=true`, `complete=false`, `official=false` and `open=[8,4,1]`. The fast verifier checks specified bounds conditional on the inputs listed above. It leaves the upstream status unchanged.

## License and disclosure

Released under the [MIT License](LICENSE).

**Use of AI.** The author directed the study of stability at α = 1/4 and selected the scope of this revision. AI assistants helped with the literature search, analysis, numerical software, verification runs, critical checks and drafting. Codex helped check the comparison with the previous release, prepare the replay data and revise the text. The author takes responsibility for the mathematical claims and the accompanying material.

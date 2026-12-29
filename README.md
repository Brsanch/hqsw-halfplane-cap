# Stable slope blowup for the half-plane one-dimensional generalized SQG equation at α = 1/4

Preprint. [Bryan Sanchez](https://orcid.org/0009-0000-6080-5407), independent researcher. Version 5.0.0 · 2026-12-29.

[Preprint DOI 10.5281/zenodo.25747725](https://doi.org/10.5281/zenodo.25747725) · [Dataset DOI 10.5281/zenodo.25747738](https://doi.org/10.5281/zenodo.25747738)

[Read the paper](stable-slope.pdf) · [LaTeX source](paper/stable-slope.tex) · [GitHub release v5.0.0](https://github.com/Brsanch/hqsw-halfplane-cap/releases/tag/v5.0.0) · [Author page](https://brsanch.github.io/results/hqsw-halfplane-profile-enclosure/)

For the half-plane one-dimensional model at α = 1/4 this paper proves stable finite-time slope blowup on an open ball of odd weighted $H^4$ data. The rescaled solution converges in weighted $H^3$. The linearized generator has simple eigenvalues 0 and 1 and no other spectrum in the closed right half-plane. The radius in the profile contraction controls coefficient error. The nonlinear stability radius is positive and unquantified.

Theorem 1.1 includes smooth compactly supported initial data. The proof checks the stationary profile within a coefficient radius of 1.6 × 10⁻¹⁵. In the spectral estimate the contribution of the nonlocal term is at most 7/5, below the transport contribution 3/2. The result concerns the one-dimensional equation only.

This version replaces the earlier conditional argument with a qualitative proof for the stated weighted space. Earlier numerical stability radii are outside the scope of this theorem. The withdrawal of the 1.2 × 10⁻¹² enclosure, the uniform parameter box and the dependent claims in versions through 2.0.1 remains in effect.

## Reproduce the numerical proof

Use a 64-bit macOS or Linux system, Python 3.12, Bash, pkg-config, a C++17 compiler with threading, and development files for dynamically linked MPFR, GMP and GMPXX. MPFR must support thread-local state. The reported runs used Apple Clang 21.0.0, CPython 3.12.3, pkg-config 3.0.11, MPFR 4.2.2 and GMP 6.3.0. The driver checks libraries using dyld on macOS and ldd on Linux. Set TMPDIR to an existing writable absolute scratch path. If it is unset, the commands below use the current directory for scratch space. The directory name may include spaces. Allow five CPU threads for the commands below or adjust the count within the supported range of one through six.

Run at the root of an unpacked copy. The default calculation suffices. The last command repeats it with 128 additional Gauss nodes per rule.

```sh
export TMPDIR="${TMPDIR:-$PWD}"
export HQSW_THREADS=5 HQSW_BACKEND=mpfr
bash second/gate.sh > default.json
bash second/gate.sh --refine > refined.json
```

Both commands run 39 tests and the complete verifier, with no network access or prebuilt executables required. Each checks 47 cells, five residual norms, all 231 retained input columns, five uniform families of omitted inputs and both whole-line comparisons. The reported Schur weights are constructed anew. An exit code of zero and the completed JSON report are required. Discard partial output after any error. The proof in the paper supplies the analytic estimates that give meaning to these checks.

## Source index

| Component in the second directory | Role |
|---|---|
| `gate.sh`, `check.py` | Tests, order and coverage checks, compiler and library selection, arithmetic comparisons and integrated driver |
| `inputs.py`, `tail.json` | Six pinned objects, signed trial and rational packet. The suggested budget for the degree-112 join is checked in native arithmetic. |
| `blocks.py`, `bounds.py` | Finite products, scalar enclosures, comparison polynomial, analytic constants, infinite families and contraction |
| `join.py`, `line.py` | Historical reference comparison and the separate integer Schur calculation |
| `directed.hpp`, `matrix.hpp`, `ball.hpp` | Directed endpoints, integer matrix products and polynomial operations |
| `nodes.hpp`, `kernel.hpp`, `sample.hpp`, `quadrature.hpp`, `verify.cpp` | Gauss rules, velocity, angular sampling and projection, native acceptance tests |
| Files beginning with `test_` | Input, arithmetic, native projection, derivative and rejection tests |

The pinned subdirectories identify the exact source commits of the archived data. The primary arrays are the center, finite matrix block and associated inventory from version 3. Three inventories from version 4 support an auxiliary comparison with its joined reference. The auxiliary comparison corrects a downward rounding in the third panel’s printed allowance, as explained in Section 8 of the paper. The aggregate bound is unchanged. No historical spectral or nonlinear conclusion enters the theorem.

## Build the manuscript

Use a complete TeX Live installation with pdfLaTeX, NewTX, microtype, mathtools, booktabs, enumitem, fancyhdr, needspace, hyperref and bookmark. From the root of a working copy run three passes in the paper directory.

```sh
cd paper
pdflatex -halt-on-error stable-slope.tex
pdflatex -halt-on-error stable-slope.tex
pdflatex -halt-on-error stable-slope.tex
```

The software is provided under the [MIT license](LICENSE).

**Use of AI.** The author selected the problem, directed the study of stability at α = 1/4 and set the scope of this revision. OpenAI Codex assisted with the literature search, mathematical analysis, implementation, numerical verification, drafting and critical review. Gemini Neon Extra High was used for adversarial examination of the analysis and manuscript. The author takes responsibility for the results and exposition.

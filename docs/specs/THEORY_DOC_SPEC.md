# Specification — companion "theory" document (LaTeX)

Status: specification for a **separate session**; nothing of the document exists yet. The session executing it should pull the repository (branch `uqfe`)
and ground itself in the files listed in §3. This spec is self-contained for the *what*; the repo is the source of truth for every *fact*.

## 1. Purpose and audience

A verbose-enough, self-contained companion document that lets a reader grasp **the formalism and the mathematical issues** of this project quickly:
the physics, the toy problem, the finite-element formulation, the solver mathematics and the current mesh/solver stack, as **implemented in `toy/`**.
Define the concepts and ideas needed to understand the material; keep derivations to what makes the formalism clear; no proofs, no excessive detail.
Reader: scientifically trained (calculus, linear algebra, some PDE intuition), **not necessarily** familiar with finite elements or fluid mechanics.
It is a **living document**: it will be extended later with what remains to be built (S1–S4 of `PLAN.md`) and with the UQ-side mathematics.

## 2. Scope

* **In scope (≤ 20 pages, excluding references/appendices if necessary but the total should stay close to 20):** physics; the toy problem; FE formulation; solver mathematics; meshing; computational aspects; a "where the formalism bites" summary.
* **UQ-side mathematics: NOT included now.** Provide a **provisional half-page** only, titled "UQ-side mathematics (provisional)", that lists the topics to be covered later without developing them:
  parameter transforms (unit cube / inverse CDF), fields as vectors with a mass-weighted inner product, weighted POD (Eckart–Young in the W-norm), the phase problem and the limit-cycle representation,
  Gaussian-process regression, sparse polynomial chaos and Sobol indices, the field-surrogate error budget, validation metrics (Q², coverage, CRPS), and the planned sensitivity / Bayesian calibration / robust optimisation / multi-fidelity layers. Tag it **[Provisional]**.
* **Status tags on every section/subsection** (a small margin or heading tag, defined in the front matter): **[Implemented]** (exists in `toy/`), **[Planned: Sn]** (n = S1–S4 of `PLAN.md` §10 / Addendum A), **[Future]**, **[Provisional]**.
  Planned items (curved isoparametric elements, steady Newton solver, rotational IPCS and BDF2-EXT2/OIFS, harmonic-extension mesh morphing, verification ladder) get a **short paragraph each** (what, why, the key equation) and nothing more.

## 3. Grounding material (read before writing; cite file paths in comments, not in the text)

| Topic | Files |
|---|---|
| Plan, decisions, state | `PLAN.md` (esp. §3–§6, Addendum A), `docs/REVIEW_GATE_B.md`, `docs/INTEGRATION_PROBE.md` |
| Toy problem, results, limitations | `toy/README.md` |
| Mesher (force equilibrium, size function) | `toy/mesh.py` |
| FE kit: reference element, P1/P2 bases, quadrature, operators, boundary tagging | `toy/fem.py` |
| Time stepping, forces, BCs | `toy/ns.py`, `toy/run_cases.py` |
| Parameterised variant used in the probe (inflow tilt, regimes, QoIs, phase-locked cycle) | `integration/cylinder_model.py` |
| Verification and cost measurements | `bench/mms_poisson.py`, `bench/microbench.py`, `bench/par_toy.py`, `bench/profile_step.py`, `bench/results/` |
| Figures available | `toy/results/*.png` (mesh, steady Re = 20, Kármán street Re = 100, force histories, level-1), `bench/results/fig1_cost_anatomy.png`, `integration/results/p4_phase_pathology.png`, `p6b_cycle_phases.png` |

## 4. Required content (the equations must match the code; notation below is a proposal — keep one consistent notation and give a notation table)

### 4.1 Physics
Incompressible Navier–Stokes with ρ = 1: `∂ₜu + (u·∇)u − ν∇²u + ∇p = 0, ∇·u = 0`. Reynolds number `Re = ŪD/ν`, vorticity `ω = ∂ₓv − ∂ᵧu`, pressure as the Lagrange multiplier of the constraint;
boundary-condition types (Dirichlet, no-slip, natural/"do-nothing" outflow `ν∂ₙu − pn = 0`). Wake physics: steady symmetric bubble, Hopf bifurcation at `Re_c ≈ 47` (state as literature value, to verify),
amplitude scaling `∝ √(Re − Re_c)`, Strouhal number, 2-D validity up to `Re ≈ 190`, confinement (blockage) effects; why laminar DNS and no RANS; what changes at higher Re / in 3-D (one paragraph, tagged [Future]).

### 4.2 The toy problem
Geometry (channel `(0,2.2)×(0,0.41)` minus a disc of radius 0.05 at `(0.2,0.2)`), inflow `u = 4·1.5Ū·y(H−y)/H²` and the mean-preserving tilted profile `×(1 + tilt·(2y/H − 1))` (show why the mean flow is unchanged), cosine start-up ramp, outflow condition.
The two regimes (steady Re ≈ 20, shedding Re ≈ 100) and the ranges used in the probe. QoI definitions: `C_D, C_L = 2F/(Ū²D)` with the variational force, `Δp`, `St = fD/Ū` from lift zero-crossings, recirculation length.
Reference benchmark values **as quoted in `toy/README.md`**, marked "from memory of Schäfer–Turek, to be verified against the paper", next to our results (taken from `toy/README.md` / `docs/INTEGRATION_PROBE.md`, not retyped from memory).

### 4.3 Finite elements
Function spaces (`H¹`, `L²`), the weak form `(∂ₜu,v) + (u·∇u,v) + ν(∇u,∇v) − (p,∇·v) = 0`, `(q,∇·u) = 0`; the saddle-point structure; the **inf–sup (LBB) condition**, why equal-order P1/P1 fails without stabilisation and why Taylor–Hood P2/P1 works;
triangulations, the reference triangle, barycentric coordinates, P1 and P2 Lagrange bases (including the local node ordering used in the code), the 7-point degree-5 quadrature rule and why degree 5 is needed (P2 convective integrand);
the **quadrature-matrix formulation** `A = Q₁ᵀ W Q₂` and the resulting operators (`M, K, K_p, D_x, D_y, G_x, G_y`, lumped P1 mass), with the relation `G ≈ −Dᵀ` up to boundary terms; natural versus essential boundary conditions in the weak form and Dirichlet elimination;
the **variational (residual) force** on the cylinder dofs and why it is preferred to stress integration; P1 geometry error of the polygonal cylinder (known limitation) and the planned curved isoparametric fix [Planned: S2].

### 4.4 The solver
Method of lines; the semi-discrete system as a **differential–algebraic system of index 2** (velocity ODE plus a divergence constraint) and why that makes monolithic time stepping expensive; projection (Chorin–Temam) ideas;
the **IPCS** scheme as implemented — (1) tentative velocity `M(u*−uⁿ)/Δt + N_AB2 + (ν/2)K(u*+uⁿ) = Dᵀpⁿ`, (2) pressure increment `K_p φ = −(1/Δt) D u*`, (3) projection `M(uⁿ⁺¹−u*) = −Δt Gφ`, `pⁿ⁺¹ = pⁿ + φ` — with a derivation of each step from the continuous equations;
Crank–Nicolson diffusion, Adams–Bashforth-2 convection and its CFL restriction (report the measured stability observations from `toy/README.md`: Δt = 1e-3 unstable, 5e-4 stable at level 0), the splitting error and the spurious pressure boundary layer, the rotational form as an upgrade [Planned: S2/S3];
steady states by time marching versus Newton's method `J δx = −R` [Planned: S3]; linear algebra: all matrices constant ⇒ sparse LU factorised once, cost per step (back-solves + sparse mat-vecs), fill and memory (use `bench/` measurements), why the solver is memory-bound in parallel (one paragraph, numbers from `PLAN.md` §2 / Addendum A);
verification: manufactured-solution orders (P2 L²: 3), benchmark comparison.

### 4.5 Meshing
Force-equilibrium (DistMesh-style) mesh generation: size function `h(x)`, spring-like edge forces, Delaunay retriangulation, boundary projection, quality metrics (minimum angle); why topology changes with geometry parameters and why that breaks field comparisons across samples;
the planned **fixed-topology template + harmonic-extension morphing** (`−∇·(κ(x)∇d) = 0` with prescribed boundary displacement, stiffness `κ` increased near the obstacle) [Planned: S4].

### 4.6 Computational aspects
Cost anatomy of a step, the quadrature-matrix versus fused-kernel evaluation of the convective term, parallel throughput of independent samples and its saturation (figures from `bench/results/`), in one to two pages at most.

### 4.7 Where the formalism bites
A one-page table: issue → mathematical origin → symptom observed in this project → status / plan item. At least: inf–sup, outflow condition, CFL, splitting error, polygonal-geometry error, topology change with geometry, phase dependence of instantaneous fields (Hopf limit cycle), bifurcation non-smoothness, mesh-noisy QoIs (recirculation length), memory-bound parallelism.

### 4.8 Appendices
Notation table; short glossary (LBB, index-2 DAE, Hopf bifurcation, Strouhal, CFL, Taylor–Hood, projection method, natural/essential BC, mass/stiffness matrix, quadrature degree); **reference list** (BibTeX or `thebibliography`): Schäfer & Turek 1996 (benchmark), Taylor & Hood 1973, Chorin 1968, Temam 1969,
Guermond–Minev–Shen 2006 (projection methods overview), Persson & Strang 2004 (DistMesh), Girault & Raviart, Elman–Silvester–Wathen (finite elements and fast iterative solvers), Williamson 1996 and Jackson 1987 (cylinder wake / critical Reynolds number), plus any others actually used.
**All bibliographic details must be marked "to verify" unless the writer can check them**; do not invent page numbers.

## 5. Format

* One file `docs/theory/theory.tex` (LaTeX, `article`, `amsmath`, `amssymb`, `bm`, `booktabs`, `graphicx`, `hyperref`, `cleveref` optional); macros for the recurring objects at the top; equations numbered and referenced; figures via `\includegraphics` from the existing repo PNGs (relative paths), each with a caption saying what it shows.
* Style: precise but readable; each section opens with a 2–3 line "what you need to know" summary; definitions in a lightly marked style (`\textbf{Definition.}`), no heavy theorem environments; at most one worked mini-derivation per section.
* Build: `pdflatex`/`latexmk` (twice for references). If no TeX toolchain is installed, try to install a minimal one (e.g. `apt-get install texlive-latex-recommended texlive-latex-extra texlive-science latexmk`; the environment has a network proxy). **Never report that the document renders unless it was actually compiled.**
  If compilation is impossible, deliver the `.tex` only and say so explicitly.
* Commit `theory.tex` and, if compiled without errors, `theory.pdf`; keep the page count ≤ 20.

## 6. Quality checks (acceptance)

1. **Code consistency:** every equation labelled "as implemented" matches `toy/fem.py` / `toy/ns.py` (signs, which operator multiplies what, which dofs are Dirichlet, where `p = 0`). List in the report any discrepancy found between code and the intended mathematics (do **not** change the code).
2. **Numbers:** every quantitative statement comes from a repo file (`toy/README.md`, `docs/INTEGRATION_PROBE.md`, `bench/results/`, `PLAN.md`); literature values are marked "to verify".
3. The document compiles without errors; no undefined references; figures present.
4. Each section carries its status tag; planned items are not described as implemented.
5. No personal data (the repository is **public**); no references to people or machines.
6. A final "How to update this document" half-page: which sections change when S1–S4 land, and where the UQ-side chapter will be inserted.

## 7. Working agreement for the executing session

* Work only under `docs/theory/` (and, if needed, add figures there); do **not** modify `toy/`, `bench/`, `uq/`, `integration/`, `PLAN.md` or other specs. If the code and the mathematics disagree, report it.
* `git pull --no-rebase` before starting and before pushing; small commits; push to the current branch (`uqfe` unless instructed otherwise); never force-push; no pull request.
* Optional logging of the session with the repository's transcript tool (`tools/transcript/README.md`): this session is started by the human, so use the default (human) labelling and keep the output under `transcripts/local/` (git-ignored); do not commit it.
* Report (≤ 15 lines): page count, compile status, sections written, discrepancies found between code and maths, references still to verify, suggested follow-ups.

# SPEC (high level): an owned 2D finite-element flow solver for the DFG cylinder, wrapped in an owned UQ library

Version 1.1 (2026-12-08; written as an ex-ante brief, without results of a previous build). Self-contained brief for a from-scratch build. It does not assume access to any earlier
implementation. It states **what** must be built and **how success is measured**; architecture, algorithms and
work organisation are left to the builder. (A companion document, `SPEC_DETAILED.md`, prescribes them; do not read
it if the experiment is meant to test unguided design.)

---

## 1. Goal

Build, bottom-up and owned end to end, two Python packages in one repository:

1. **`ufe`**: a 2D finite-element solver for the incompressible Navier–Stokes equations, including its own mesh
   generator. It must reproduce the **DFG "flow around a cylinder" benchmark** (Schäfer & Turek 1996), both the
   steady case and the periodic **von Kármán vortex street**.
2. **`uqkit`**: a **solver-independent** uncertainty-quantification library for scalar **and field** outputs:
   design of experiments, field reduction, surrogate models, sensitivity analysis and Bayesian calibration (robust
   optimisation and multi-fidelity as stretch goals).

The two meet through a thin adapter that exposes the solver as a UQ "model". The final product is an **end-to-end
UQ study** on the cylinder problem: uncertain fluid properties, inflow and obstacle geometry → solver runs → surrogates
of scalar quantities and of full flow fields → sensitivity indices → calibration from synthetic observations.

Priority: **representative and trustworthy**, not record accuracy. The solver must be accurate enough that the UQ
results mean something, and cheap enough that campaigns of 10²–10³ runs fit on one workstation.

## 2. Ground rules

| Topic | Rule |
|---|---|
| Ownership | Mesh generation, finite-element spaces and assembly, time stepping, nonlinear solvers, physics, QoI extraction, and every UQ method are **written in the project**. |
| Allowed external code | `numpy`, `scipy` (sparse matrices and direct solvers, `scipy.linalg`, `scipy.optimize`, `scipy.stats.qmc`, `scipy.spatial.Delaunay`, ARPACK via `scipy.sparse.linalg`), `numba` (optional, for hot loops), `matplotlib` (figures only), `scikit-learn` (**only** as a test oracle or baseline, never inside a delivered method), `pytest`, `ruff`. |
| Forbidden | FE/CFD frameworks (FEniCS, Firedrake, scikit-fem, deal.II, …), external meshers (gmsh, triangle, meshpy, …), AMG/solver frameworks used as the main solver, and UQ libraries (PyMC, emcee, GPy/GPyTorch, chaospy, SALib, OpenTURNS, UQpy, BoTorch, Optuna, …). |
| Language | Python ≥ 3.11 (3.13 recommended). A single `uv`-managed environment is recommended. |
| Independence | `uqkit` never imports `ufe`. Core `ufe` never imports `uqkit`; only the adapter module does. |
| Hardware | One workstation: about 14 cores, 16 GB RAM, no GPU. Nothing may require a cluster. |
| Reproducibility | Every run is described by a serialisable configuration. Results are deterministic given the configuration and seed, and identified by a hash of the configuration. |
| Failures are data | A diverged, non-converged or geometrically invalid run returns an explicit status code, never NaN outputs flagged as success. UQ methods state how they treat failed rows. |
| Tests | Fast test suite in under ~2 minutes; long benchmarks are marked slow or live in scripts. `ruff` clean. |

## 3. The physical problem (normative)

Channel `[0, L] × [0, H]`, `L = 2.2`, `H = 0.41`. Circular cylinder of diameter `D = 0.1` centred at `(0.2, 0.2)`
(slightly below the channel axis). Density 1, kinematic viscosity `ν = 10⁻³`.

* Inflow (x = 0): parabolic profile `u = 4 U_max y (H − y) / H²`, `v = 0`; mean velocity `Ū = 2 U_max / 3`.
* Walls (y = 0, H) and cylinder: no-slip.
* Outflow (x = L): natural ("do-nothing") condition.
* `Re = Ū D / ν`. Drag and lift coefficients `C_D, C_L = 2 F_{D,L} / (Ū² D)`. Pressure difference
  `Δp = p(0.15, 0.2) − p(0.25, 0.2)` (front and rear points of the cylinder). Strouhal number `St = D f / Ū`.
  Recirculation length `L_a` = length of the closed wake behind the cylinder, measured from the rear point.

| Case | Inflow | Regime | Required quantities |
|---|---|---|---|
| **2D-1** | `U_max = 0.3` (Re = 20) | steady | `C_D`, `C_L`, `Δp`, `L_a` |
| **2D-2** | `U_max = 1.5` (Re = 100) | periodic shedding | `C_D,max`, `C_L,max`, `St`, `Δp` at half a period after the `C_L` maximum |

Reference intervals (Schäfer & Turek 1996; **check them at the source before encoding them in tests**):

| 2D-1 | `C_D` ∈ [5.57, 5.59] | `C_L` ∈ [0.0104, 0.0110] | `L_a` ∈ [0.0842, 0.0852] | `Δp` ∈ [0.1172, 0.1176] |
|---|---|---|---|---|
| **2D-2** | `C_D,max` ∈ [3.22, 3.24] | `C_L,max` ∈ [0.99, 1.01] | `St` ∈ [0.295, 0.305] | `Δp` ∈ [2.46, 2.50] |

High-accuracy 2D-1 values (Nabh 1998): `C_D = 5.57954`, `C_L = 0.0106189`, `Δp = 0.11752`.

## 4. Required capabilities

### 4.1 Solver (`ufe`)

| # | Capability | Must |
|---|---|---|
| S-a | **Mesh generation** of the channel-with-obstacle domain, with local refinement near the obstacle and in the wake, and at least **two resolution levels** (a cheap level for UQ campaigns, a finer one for verification). Boundary parts identified by named tags. | yes |
| S-b | **Inf–sup stable mixed finite elements** for velocity and pressure on triangles, with an **accurate representation of the curved obstacle boundary**. | yes |
| S-c | **Unsteady solver** able to run 2D-2 to a periodic state, cheap enough on the campaign level for the budget of §1. | yes |
| S-d | **Steady solver** for 2D-1 (and for any steady state below the shedding onset). | yes |
| S-e | **Accurate force evaluation** on the obstacle (drag and lift), plus point pressure probes. | yes |
| S-f | **Parametrised case**: inflow speed, viscosity, inflow asymmetry, and obstacle geometry (at least radius and vertical position; ideally an elliptical obstacle with aspect ratio and angle). Sampled geometries must keep **fields comparable across samples** (same field length, no ad-hoc interpolation noise). | yes |
| S-g | **Outputs for the periodic regime that stay meaningful under small parameter changes**: scalar statistics (frequency, mean and fluctuation of forces) and field representations chosen and justified by the builder (e.g. time statistics, harmonic content, phase-aligned snapshots). Instantaneous snapshots alone are not sufficient (see §6). | yes |
| S-h | **Restartable runs** and run identity by configuration hash; explicit failure statuses (e.g. time-step blow-up, mesh failure, non-convergence). | yes |
| S-i | Steady **Newton** solver with quadratic convergence; **parametric derivatives** of QoIs; **linear stability** of the steady state (leading eigenvalues, critical Reynolds number of the shedding onset). | stretch |

### 4.2 UQ library (`uqkit`)

| # | Capability | Must |
|---|---|---|
| U-a | Parameter spaces with distributions, roles (uncertain / design / calibrated / fixed) and a canonical coordinate system. | yes |
| U-b | Result and dataset containers for scalars + fields with status codes; **resumable** studies; parallel execution on local processes. | yes |
| U-c | Designs of experiments: Monte Carlo, Latin hypercube, quasi-Monte Carlo (Sobol), designs for Sobol indices and Morris screening. | yes |
| U-d | **Field reduction** (PCA/POD) using the **finite-element inner product** (mass matrix weights) rather than the plain Euclidean one. | yes |
| U-e | **Surrogates**: an own Gaussian process (anisotropic kernel, hyperparameter fit, predictive variance), an own polynomial chaos expansion, and a field surrogate (reduction + regression), all with cross-validation metrics (Q², coverage of predictive intervals). | yes |
| U-f | **Sensitivity analysis**: Sobol first and total indices with confidence intervals; Morris; per-node Sobol maps for field outputs. | yes |
| U-g | **Bayesian calibration**: likelihood with observation noise **and surrogate uncertainty**, at least two posterior engines (e.g. Laplace + an MCMC or SMC sampler), convergence diagnostics. | yes |
| U-h | Robust optimisation under uncertainty (risk measures such as CVaR, sample-average approximation, Bayesian optimisation). | stretch |
| U-i | Multi-fidelity estimation and surrogates using the mesh levels as fidelities. | stretch |

### 4.3 Integration

* An adapter exposes the solver as a `uqkit` model (parameters in, scalars + fields + status out). It must work
  in a pool of worker processes.
* An **end-to-end study** in the steady regime (≥ 3 parameters) and one in the periodic regime (≥ 3 parameters
  including at least one geometric parameter). Sample sizes are chosen by the builder from the measured cost and
  justified (e.g. by learning curves). Each produces surrogate cross-validation
  scores for scalars and fields, sensitivity indices, and a calibration against synthetic data generated by a
  **finer mesh level** than the one the surrogate was trained on (no "inverse crime").

## 5. Acceptance targets

| Area | Target |
|---|---|
| FE verification | Manufactured-solution tests show the theoretical convergence orders of the chosen elements (velocity and pressure, L² and H¹). A curved-boundary test shows the curved representation restores the optimal order. A known exact Navier–Stokes solution (e.g. Kovasznay flow) converges at the expected order. The time scheme shows its design order on an exact unsteady solution (e.g. Taylor–Green). |
| DFG | **Every 2D-1 and 2D-2 quantity inside the reference intervals on the finest delivered level.** On the campaign level, report the deviation from the finest level. |
| Cost | Campaign-level runs cheap enough that a study of 10²–10³ samples fits in about a day on the workstation. Report the measured cost per run and how throughput scales with the number of worker processes. |
| UQ known answers (synthetic, before any solver data) | Sobol indices of the Ishigami function within confidence intervals of the analytic values. GP interpolates noise-free data and has calibrated predictive intervals on standard test functions. PCE is exact on polynomials. Weighted POD equals the optimal reduction in the weighted norm. Every calibration engine recovers a conjugate linear-Gaussian posterior. |
| UQ on solver data | For every scalar and field output: cross-validated accuracy (e.g. Q²) and predictive-interval coverage, with learning curves (score vs number of runs) and a comparison with a simple baseline; outputs that cannot be learned are identified and explained. Sobol indices consistent with dimensional analysis (dimensionless outputs depend on Ū and ν only through Re). Calibration: empirical coverage of posterior intervals over repeated synthetic truths, compared with the nominal level. |
| Robustness | Corner-of-box samples that fail are recorded with a status and do not break studies. |

## 6. Known hazards (what will go wrong if ignored)

1. **Phase.** In the shedding regime, a small change of a parameter shifts the vortex phase at any fixed time, so
   instantaneous fields are expected to be very hard to learn with surrogates. Choose output representations that
   do not depend on the phase.
2. **Bifurcation.** Shedding starts at a critical Reynolds number (a Hopf bifurcation; Re_c ≈ 47 for an unconfined
   circular cylinder; channel confinement, the off-centre position and the obstacle shape shift it by amounts to be
   determined). Parameter boxes straddling it give non-smooth input-output maps; the builder decides how to handle
   the transition.
3. **Mesh topology.** If the mesh changes topology between geometry samples, fields are no longer comparable.
4. **Time-step stability** depends on velocity and mesh size. Corner samples can blow up and must be detected.
5. **Accuracy budget.** The mesh that makes campaigns affordable may not resolve every benchmark quantity.
   Quantify the discretisation error of the campaign level against finer levels and state what it is good for.
6. **Reference data.** Take benchmark values and literature constants from the source (cite it in the code), and
   check that conventions match (e.g. Re based on the mean or the maximum inflow velocity).

## 7. Open questions the builder must settle (and document)

1. Element pair, time-stepping scheme, treatment of the convective term, and the time-step constraint that follows.
2. Mesh resolution levels: what accuracy each gives on each output, at what cost.
3. How to vary the geometry while keeping fields comparable across samples, and over which parameter range this
   remains valid.
4. Where the shedding onset lies across the parameter box, and how studies deal with the two regimes.
5. How long each unsteady sample must run for its statistics to be converged, everywhere in the box.
6. Which output representations of the periodic regime surrogates can actually learn.
7. Which surrogate suits which output, and how many runs are needed for a given accuracy.
8. Which observables make the calibration problem identifiable.
9. Achievable parallel throughput on the workstation, and hence realistic study sizes.

## 8. Deliverables

1. The repository: both packages, tests, benchmark scripts, a README with setup and quickstart.
2. A short **design note** (`docs/DESIGN.md`): architecture, the data contract between the packages, the numerical
   choices and why.
3. **Verification report** (`docs/VERIFICATION.md`): convergence tables, DFG tables per mesh level, costs.
4. **Study reports** (`docs/STUDY_STEADY.md`, `docs/STUDY_UNSTEADY.md`): designs, CV scores, sensitivity indices,
   calibration results, figures (fields, parity plots, Sobol maps, posteriors).
5. A **build log** (`docs/BUILD_LOG.md`): what was attempted, what failed, what changed, open issues.

## 9. Out of scope

3D, turbulence models, MPI/cluster execution, GPUs, adjoint methods, neural-network surrogates, a weak-form DSL,
graphical user interfaces.

## 10. Suggested milestones (gates; the builder may reorganise them)

| Gate | Content |
|---|---|
| G1 | Mesh + FE verified (manufactured solutions). UQ core + designs + reduction + surrogates verified on synthetic data. |
| G2 | DFG 2D-1 and 2D-2 reproduced on two levels; restart, failure statuses, run identity. Sensitivity + calibration verified on synthetic data. |
| G3 | Parametrised case (incl. geometry) + phase-independent outputs + adapter; first steady end-to-end study. |
| G4 | Periodic-regime study with calibration against a finer-level truth. |
| G5 (stretch) | Newton/derivatives/stability; robust optimisation; multi-fidelity. |

# PLAN.md — Owned FE flow solver wrapped in UQ (draft v0.1, to iterate on)

Status: **draft for discussion.** Everything marked *(measured)* comes from code in `bench/` or `toy/`;
everything marked *(estimate)* has not been measured; reference values marked *(memory)* must be re-checked.

---

## 1. Goal and scope

Build, bottom-up and owned (mesh, discretisation, time scheme, physics in our code; generic linear algebra / applied
maths libraries stay external), a small but representative **finite-element CFD solver**, then wrap it for
**uncertainty quantification on high-dimensional (field) quantities**:

* varying geometry, fluid properties, inflow / forcing fields, boundary conditions;
* then: surrogate modelling over fields, sensitivity analysis, calibration (synthetic data first),
  robust optimisation, multi-fidelity.

Reference problem: **2D laminar von Kármán street** behind a cylinder in a channel (DFG benchmark geometry).
Priority is *visual and representative*, not finely accurate — but accurate enough that UQ results mean something.

Decisions already taken (from discussion):

| Topic | Decision |
|---|---|
| Physics | 2D laminar incompressible Navier–Stokes (DNS, no RANS), Re ≈ 20–150 |
| "Own the stack" | physics, meshing, FE, time-stepping, UQ methods in our code; numpy/scipy/BLAS/sparse solvers external |
| Language | Python (numpy/scipy) first; numba or C++ only where profiling demands |
| Target machine | user's workstation: **14 cores, 16 GB RAM**; parallelism designed in from day one |
| Cluster | later; keep in mind (see §9), no work now |
| Outputs | scalars **and** full space–time fields (PCA/POD/KLT, high-dimensional surrogates) |
| Calibration | synthetic "experimental" data first, from a finer setting (finer mesh on few samples) |
| Fidelity | multi-fidelity left open; assemble simple bricks first |

## 2. What the prototype already shows *(measured)*

Code: `bench/` (micro-benchmark, P2 assembly, MMS test) and `toy/` (mesher, Taylor–Hood kit, IPCS solver, plots).
Details of the toy: [`toy/README.md`](toy/README.md). Figures in `bench/results/` and `toy/results/`.

* **The solver works first time at benchmark level.** Steady Re=20 on 2,936 triangles: C_D 5.575 / ref 5.580 *(memory)*, Δp 0.1170 / 0.1175.
  Re=100 on 4,811 triangles: St 0.3005, C_D,max 3.226, C_L,max 1.003 — all inside the DFG bands *(memory)*.
* **Single-run cost is small.** A full unsteady run (T = 8, ~15 shedding periods) takes 77 s (3 k tri) / 176 s (4.8 k tri) on one core of the
  cloud container, ~1.5× faster per core on the user's machine (Core Ultra 5 235H: 14 cores = 4P + 8E + 2LP-E, no hyperthreading).
* **Parallel throughput is memory/cache-limited, not core-limited** *(measured on the user's machine, `bench/par_toy.py`)*:
  aggregate throughput plateaus at ~7 workers (level 0: ~1,290 steps/s ≈ 6,800 runs/day; level 1: ~700 steps/s ≈ 2,500 runs/day), with no gain from the
  remaining cores. Profile (`bench/profile_step.py`): a step streams ~38 MB of factors/matrices (3 LU back-solves ≈ 42 % of the time,
  convective term ≈ 29 %), far beyond the 22 MB L2 / 18 MB L3. Done so far (exact math, level-0 run 77 s → 51 s on the container): fused numba convective kernel,
  force residual on cylinder rows only. **Parked** (revisit only if it blocks): lumped (HRZ) projection instead of the mass solve
  (identical QoIs to 4 digits at Re=20/100 level 0, −25 % time), OIFS/semi-Lagrangian to cut the number of LU solves, ensemble-batched multi-RHS solves, MKL PARDISO.
  Planning figure until then: **~2,500–7,000 unsteady runs/day** on the workstation, 6–7 workers.
* **Cost anatomy** (`bench/results/fig1_cost_anatomy.png`): factorise once (0.24 s at 40 k scalar P2 dofs), then every step is
  back-substitution; direct back-solve beats AMG ~15× for the 2D pressure Poisson; LU memory (not time) is what limits
  mesh size per worker at 14 workers (≈ 1.1 GB each): COLAMD ordering is 2–8× faster to factor, MMD ordering halves the memory.
* **P2 assembly verified:** MMS Poisson converges at order 3.0 (`toy/` and `bench/mms_poisson.py`).

Implication: **a 2D laminar unsteady campaign of 10³–10⁴ samples is affordable on the workstation.** The hard
parts are not the compute, they are the points in §5.

## 3. Architecture (proposed)

Layered, each layer testable alone, each specifiable to a sub-agent.

```
src/ufe/                       (package name TBD)
  mesh/      geometry description -> triangulation; parametric template + morphing; boundary tagging
  fem/       reference elements (P1,P2,...), quadrature, dof maps, Q-matrix operator assembly
  physics/   weak forms: Stokes, Navier-Stokes, (later: scalar transport, turbulence closure hooks)
  time/      integrators (IPCS now; BDF2-EXT2, semi-Lagrangian/OIFS options)
  linalg/    solver backends behind one interface (SuperLU now; AMG / PETSc-like later)
  cases/     case spec = (geometry params, fluid params, inflow/forcing params, numerics) -> serialisable
  qoi/       scalar QoIs (forces, St, ...), field extraction on a FIXED output grid, phase-aware statistics
  runner/    ensemble execution: process pool, caching by config hash, failure handling, provenance
  uq/        sampling, field compression (PCA/POD/KLT), surrogates, sensitivity, calibration, robust opt, multi-fidelity
  viz/       contour / diagnostics used by tests and reports
tests/       pytest: unit + verification ladder + regression on reference QoIs
benchmarks/  perf scripts (the current bench/)
examples/    toy -> runnable notebooks/scripts
```

Design rules that keep the door open for harder physics (see §6):

1. **Coefficients are fields** (viscosity, density, forcing, inflow) — never baked-in scalars. Eddy viscosity or non-Newtonian ν later is then just a field.
2. **Weak form → operator pipeline** (the `QᵀWQ` formulation) is element- and dimension-agnostic: P3, tets, scalar fields are additions, not rewrites.
3. **Boundary conditions by tag**, registered in the case spec (Dirichlet, natural, time-dependent functions, body forces).
4. **Solver and time-integrator interfaces** are swappable; matrices-constant-factorise-once is an *optimisation of one integrator*, not an assumption of the framework.
5. **Stable dof numbering and a fixed output grid** — a sample is a fixed-length vector; this is what makes field UQ possible.
6. **Every run is described by a serialisable config; results are addressed by its hash** (reproducibility, resume, cluster).

## 4. Numerical choices and upgrade paths

| Item | Now (toy) | Upgrade path / when |
|---|---|---|
| Elements | Taylor–Hood P2/P1 | P3/P2 if accuracy needed; tets for 3D |
| Geometry | straight chords (P1) → ~2 % on C_L,max at 3 k tri | curved isoparametric P2 boundary (M1) |
| Time | IPCS, CN + AB2 (explicit convection) | rotational form; BDF2-EXT2; OIFS/semi-Lagrangian to lift the CFL limit (dt=1e-3 blew up, 5e-4 fine at h_min=0.004) |
| Linear algebra | SuperLU, factor once | AMG/iterative + block preconditioners for 3D or > 3·10⁵ dofs |
| Outflow | do-nothing, p=0 | backflow stabilisation if Re/forcing grows |
| Mesher | DistMesh-style, topology varies | **fixed-topology template + morphing** (M2) — required for field UQ over geometry |
| Start-up | cosine ramp of inflow over 0.5 | start from a restart state (skip transient) in UQ campaigns |

## 5. What will actually be hard for UQ on fields

1. **Phase.** A small change in St moves vortices by an arbitrary phase at fixed time → instantaneous fields are wildly
   nonlinear in the parameters; surrogates fail. Outputs must be **phase-invariant**: time-mean field, RMS field,
   complex harmonic amplitude fields at f₀, 2f₀, phase-locked snapshots (phase from the C_L zero-crossing), plus
   frequency/amplitude scalars. Full space–time fields still get stored and are useful for POD/KLT-in-time, DMD, and
   as "raw material", but surrogates target the invariant representations first.
2. **Bifurcation at Re_c ≈ 47** (Hopf): amplitude ∝ √(Re − Re_c). A parameter range straddling it gives a non-smooth map. Plan: separate regimes
   (steady Re < 45 vs unsteady Re ≥ 70) and treat the transition as its own experiment.
3. **Mesh topology** must not change across samples (§3/§4), otherwise every field comparison needs interpolation noise.
4. **Numerical noise** must stay below the signal: fixed mesh, fixed dt chosen for the worst-case corner of parameter space,
   consistent transient handling, St estimated by fitting over ≥ 10 periods.
5. **Failure modes at the corners of the box** (CFL blow-up, mesh distortion) must be detected and masked, not silently averaged.
6. **Storage**: full space–time per sample ≈ 16 MB at fine level (4 fields × 2.5 k vertices × 400 snapshots, float32) → 10³ samples ≈ 16 GB. Store
   reduced outputs by default; full fields for a designated subset.
7. **Input fields** (random inflow profile, boundary roughness) via KL expansion: dimension 5–50 is where surrogate sample requirements bite.

## 6. Physics ladder, and what changes when the physics gets harder

Ladder (each rung reuses everything below): Stokes → steady NS (Re ≤ 40) → unsteady cylinder (Re 70–150) → time-dependent inflow/forcing
(lock-in) → multiple obstacles / shape variations → scalar transport (heat) → …

| Harder problem | What it needs | Prepared by |
|---|---|---|
| Higher Re (> 200) | 3D transition → leave 2D; stabilisation (SUPG/VMS), finer meshes, semi-implicit convection | rule 4 (swappable integrators) |
| 3D | tets, iterative solvers + block preconditioners, C++/MPI | rules 2, 4; solver interface |
| Turbulence (RANS/LES) | extra transported fields, ν_t(x) in the diffusion operator | rule 1 (coefficients are fields) |
| Heat / species | advection–diffusion with stabilisation | rule 2 |
| Non-Newtonian ν(γ̇) | Newton/Picard, matrices no longer constant | rule 4 |
| Moving/deforming geometry (shape optimisation, FSI) | ALE / mesh morphing | M2 mesh-morphing work |
| Time-dependent inflow, body forcing | RHS/BC functions of time; matrices unchanged | rule 3 |

## 7. UQ design

**Parameter taxonomy for the cylinder problem** (first-pass; to be prioritised with the user):

* *Fluid*: ν (⇔ Re). *Inflow*: amplitude Ū, profile shape, KL-perturbed profile, pulsation amplitude/frequency.
* *Geometry*: R, cylinder position (cx, cy), ellipse aspect ratio / angle of attack, a second obstacle, channel height.
* *Forcing / BC*: localised body force, outflow pressure level, rotating cylinder (control).
* *Numerical nuisance* (for multi-fidelity): mesh level, dt.

**Outputs**: scalars (St, mean/rms C_D & C_L, C_D,max, Δp, recirculation length, onset time) and fields (time-mean, RMS,
harmonic amplitudes, phase-locked snapshots, full space–time on the fixed output grid).

**Method ladder** (each step is a small, checkable brick):

1. Sampling designs: Sobol/Halton, LHS, Morris trajectories; convergence monitoring.
2. Field compression: PCA/POD (snapshot method), KLT, space–time POD; truncation by energy and by downstream error.
3. Surrogates: GP on reduced coefficients, polynomial chaos (sparse), kernel ridge, small NNs; always with held-out error and uncertainty.
4. Sensitivity: Morris screening, Sobol indices (surrogate-based, with bootstrap CIs), HSIC, active subspaces; *pixel-wise sensitivity maps* as the visual deliverable.
5. Calibration: synthetic data from a finer-mesh run + noise model + sensor operator (probes / sub-window "PIV-like" / integrated forces);
   avoid the inverse crime; MAP + Laplace, MCMC on surrogate, ensemble Kalman inversion; posterior-predictive field checks.
6. Robust optimisation: E[J] + κ·σ[J] and CVaR on surrogate (design = geometry, uncertain = inflow / ν); adjoint later if gradients matter.
7. Multi-fidelity: coarse/fine pairs (co-kriging, MFMC/MLMC), with calibration of the bias between levels.

## 8. Verification & validation ladder

1. Poisson MMS (done: order 3.0) → 2. Stokes with exact solution, inf–sup check → 3. Kovasznay flow (exact NS, Re = 40) →
4. Taylor–Green vortex (time-order) → 5. lid-driven cavity vs. Ghia et al. → 6. DFG 2D-1 and 2D-2 (done at toy level) →
7. mesh-convergence study of St / C_D / C_L (levels 0, 1, 2 …) → 8. regression suite on reference QoIs with tolerances → 9. each UQ method on analytical test functions *before* it sees solver output.
Reference values quoted here are from memory of Schäfer & Turek (1996): **check against the paper**.

## 9. Parallelism, storage, deployment

* **Workstation**: one sample = one process (`spawn`), BLAS/OpenMP threads pinned to 1, SuperLU is serial; ≈ 0.1–0.2 GB per worker at fine level.
  Measured: throughput saturates at ~7 workers (§2) — use 6–7 workers and leave the rest for the OS.
* **Ensemble runner**: manifest of configs (JSONL) → idempotent results keyed by config hash → resumable; failures recorded, not dropped.
* **Storage**: per-sample compressed `npz`/HDF5-or-zarr; reduced outputs always, full fields for a subset; fixed output grid + solver-mesh fields for reference runs.
* **Cluster (paused)**: because of the manifest/hash design, a Slurm array job is "chunk the manifest"; executor interface (local pool | Slurm) kept abstract. Open points for later: scheduler, shared filesystem, environment packaging.
* **Where C++/numba might pay off (decide only after profiling)**: convective-term evaluation, AMG, ensemble-batched multi-RHS solves for fixed-geometry subproblems (pressure Poisson matrix is shared across samples; velocity matrix is shared only if ν and dt are).

## 10. Work packages (handoff-ready units) and milestones

Each WP gets a spec (inputs, outputs, interfaces, tests, definition of done) before any sub-agent starts.

| WP | Content | Depends on | Done when |
|---|---|---|---|
| WP0 | Repo scaffold, env, CI-style test command, packaging of `bench/` & `toy/` into `src/ufe` | — | `pytest` green, one-command toy run |
| WP1 | Mesh: geometry spec, boundary tagging, **fixed-topology parametric template + morphing**, quality guards | WP0 | same connectivity for all samples in the parameter box; min-angle guard |
| WP2 | FE core: elements, quadrature, Q-matrix assembly, **curved P2 boundary**, coefficient fields | WP0 | Poisson/Stokes MMS orders; curved-cylinder area/perimeter exact |
| WP3 | NS solver: IPCS (+ rotational), BDF2-EXT2 option, restart states, BC registry, time-dependent inflow/forcing | WP2 | Kovasznay, Taylor–Green orders; DFG QoIs inside bands |
| WP4 | Verification suite & regression harness | WP2–3 | §8 items 1–8 automated |
| WP5 | QoI & field extraction: forces, St fit, fixed output grid, phase-locked/mean/RMS/harmonic fields | WP3 | invariant outputs smooth along a 1-D Re sweep |
| WP6 | Ensemble runner: manifests, hashing, pool, failures, storage | WP3, WP5 | 14-worker campaign of 500 runs resumable and reproducible |
| WP7 | UQ slice 1 (steady regime, d ≈ 3–5): sampling, PCA, GP, Sobol maps | WP5–6 | visual sensitivity maps + held-out error |
| WP8 | UQ slice 2 (unsteady, invariant outputs), input fields via KL | WP7 | surrogate error budget on St, mean/RMS fields |
| WP9 | Synthetic calibration (fine-mesh truth, noise, sensors), multi-fidelity | WP8 | posterior recovers truth; no inverse crime |
| WP10 | Robust optimisation; cluster executor; harder-physics extension spike | WP8–9 | demo problem + deployment note |

Suggested order / milestones:

* **M0 (done)** — prototype: benchmark, toy solver, figures, this plan.
* **M1** — WP0, WP2 (curved boundary), WP3 hardening, WP4: a trusted solver. *Gate: verification ladder green, QoIs inside DFG bands at two mesh levels.*
* **M2** — WP1, WP5: parametric case → fixed-length samples and invariant outputs. *Gate: smooth 1-D sweeps in Re, R, cy.*
* **M3** — WP6, WP7: first end-to-end UQ result with visuals on the steady regime.
* **M4** — WP8: unsteady UQ.
* **M5** — WP9; **M6** — WP10 (+ cluster).

## 11. Risks

| Risk | Mitigation |
|---|---|
| Surrogates fail on phase-dependent fields | invariant outputs by design (§5); keep full fields only as raw material |
| Parameter box crosses the Hopf bifurcation | separate regimes; dedicated experiment for the transition |
| Fixed-topology morphing limits geometric variability | quantify admissible range; fall back to a few templates or ALE-style remeshing with interpolation |
| Explicit-convection CFL at corner samples | dt set by worst-case corner with margin; semi-Lagrangian/OIFS upgrade if too costly |
| Memory at 14 workers | per-worker budget ≈ 1.1 GB; MMD ordering or iterative solver if meshes grow |
| Reference values misremembered | check against Schäfer & Turek before they enter tests |
| Over-engineering before UQ results exist | gates above: one visible UQ result by M3 |

## 12. Open questions for the next iteration

1. **Parameter priorities**: which of the §7 inputs matter most (geometry? inflow fields? forcing)? Which are the first 3–5 for slice 1?
2. **Geometry freedom**: cylinder radius/position only, or shapes (ellipse, second obstacle)? This decides the mesh-morphing design.
3. **Regime first**: start with steady (Re 20–40, fast, smooth) for the first UQ slice, then unsteady — agreed?
4. **Own vs. borrow on the UQ side**: re-code GP / PCE / Sobol / MCMC ourselves too, or use scikit-learn/scipy for these generic pieces?
5. **Repo layout and tooling**: package name, `pytest`, environment manager, formatter, Python version.
6. **Field output form**: preferred fixed output grid (resolution, window around the cylinder + wake vs. the whole channel).
7. **Calibration observables**: probes, sub-window PIV-like fields, forces — which are realistic for the user's engineering case?
8. **Hardware measurement**: OK to run `bench/microbench.py` on the 14-core machine to replace the extrapolations in §2?

# PLAN.md — Owned FE flow solver wrapped in UQ (draft v0.2, to iterate on)

Status: **draft for discussion.** v0.2 = v0.1 + decisions of review 1 (§1b), lock-in matrix (§3), two work tracks (§10), orchestration options (§13). **No further work starts without an explicit go.** Everything marked *(measured)* comes from code in `bench/` or `toy/`;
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

## 1b. Decisions accepted in review 1

| # | Decision |
|---|---|
| D1 | Case = declarative, serialisable config (geometry builder + tags, physics + BCs, numerics, outputs); cylinder-channel is the first case family, case families are plugins |
| D2 | Two solver modes on one discretisation: time-marching (IPCS, exists) and **steady Newton** (to add; gives smooth outputs, derivatives, linear-stability low-fidelity model) |
| D3 | Parameters carry roles (`uncertain` / `design` / `calibrate` / `nuisance`) and types (scalar, categorical, field-valued via KL) |
| D4 | Mesh = topology separate from geometry; geometry is a map. Geometry UQ = **fixed template mesh + deformation** (harmonic extension solved with our own FE, stiffened near the obstacle) |
| D5 | **Fields live as dof vectors on the template mesh** (reference coordinates); resampling to a physical grid only on demand (sensor operators on the solver side) |
| D6 | No weak-form DSL: weak forms are small kernels + a generic assembler (vectorised `QᵀWQ` for linear forms, numba for nonlinear ones); coefficients are fields |
| D7 | UQ backbone: `ParamSpace → Model → Result → Dataset`; surrogates share the model interface; field reduction uses the FE L2 inner product (mass matrix); raw-data policy: full space–time only for a flagged subset (reference / validation / calibration truth), reduced outputs + restart states otherwise |
| D8 | **UQ wrapper is built as an independent, solver-agnostic library tested on synthetic data** (spec: [`docs/specs/UQ_WRAPPER_SPEC.md`](docs/specs/UQ_WRAPPER_SPEC.md)); pure Python; own GP / PCE / POD / sensitivity / Bayesian inference / robust-opt wrappers; sklearn + scipy allowed, PyMC-class libraries not |
| D9 | Efficiency work is parked (§2); the solver code is **frozen** until the S-track go (§10) |
| D10 | Avoid early lock-in: freeze only what is cheap to freeze and costly to change (§3 matrix) |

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

## 3. Architecture

Two tracks meeting at one data contract:

```
 Track S (solver)                              Track U (UQ library, independent)
 mesh -> fem -> physics -> time/solve          core(ParamSpace, Result, Dataset, Executor)
   -> cases -> qoi/fields -> Model adapter  ==> design, reduce, surrogate, sensitivity,
                       (contract: UQ_WRAPPER_SPEC §2)  calibrate, robust, multifid, report
```

Solver-side layout (target, **not started**): `src/ufe/{mesh,fem,physics,time,linalg,cases,qoi,runner}`, `tests/`, `benchmarks/` (today's `bench/`), `examples/`.
UQ-side layout: `uq/uqkit/...` (see spec). The prototypes `bench/` and `toy/` stay untouched until the S-track go.

Design rules (unchanged from v0.1, now D-numbered where decided):
1. Coefficients are fields. 2. Weak form → operator pipeline is element/dimension-agnostic (D6). 3. Boundary conditions by tag.
4. Solver/time-integrator interfaces swappable. 5. Stable dof numbering, fixed-length samples (D5). 6. Every run described by a serialisable config, results addressed by its hash.

### Lock-in matrix (D10)

| Freeze now (cheap to freeze, costly to change) | Keep open, with a hook now |
|---|---|
| Field = dof vector on a template mesh + `FieldSpec` (n_nodes, n_comp, L2 weights, reference coords, mesh_id) | Element order (spaces take `k`; only k=2 implemented) |
| `Result` / `Dataset` schema with `schema_version`; `Status` enum | Spatial dimension (coordinate arrays `(n, dim)`; dim = 2 today; kernels dimension-agnostic where free) |
| Parameter roles + unit-cube / standard-normal transforms in `ParamSpace` | Time integrator and linear solver (interfaces; IPCS + SuperLU today) |
| Canonical-JSON config hashing as run identity | Coefficients as fields (constants today, field-capable API) |
| Boundary tags as strings | Storage backend (npy + JSON now; zarr/HDF5 behind the same `Dataset` API) |
| Time axis fixed length per `FieldSpec` (resample/phase-normalise upstream) | Executor (local pool now; Slurm later) |
| | Reducer / surrogate / sampler implementations (protocols) |
| | Physics model abstraction (do **not** generalise beyond Stokes/NS until a second physics is needed) |

Not to be built yet: weak-form DSL, 3D, turbulence, MPI, adjoints (until the Newton solver exists), AMG, neural-network surrogates.

## 4. Numerical choices and upgrade paths

| Item | Now (toy) | Upgrade path / when |
|---|---|---|
| Elements | Taylor–Hood P2/P1 | P3/P2 if accuracy needed; tets for 3D |
| Geometry | straight chords (P1) → ~2 % on C_L,max at 3 k tri | curved isoparametric P2 boundary (S2) |
| Time | IPCS, CN + AB2 (explicit convection) | rotational form; BDF2-EXT2; OIFS/semi-Lagrangian to lift the CFL limit (dt=1e-3 blew up, 5e-4 fine at h_min=0.004) |
| Linear algebra | SuperLU, factor once | AMG/iterative + block preconditioners for 3D or > 3·10⁵ dofs |
| Outflow | do-nothing, p=0 | backflow stabilisation if Re/forcing grows |
| Mesher | DistMesh-style, topology varies | **fixed-topology template + morphing** (S4) — required for field UQ over geometry |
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
| Moving/deforming geometry (shape optimisation, FSI) | ALE / mesh morphing | S4 mesh-morphing work |
| Time-dependent inflow, body forcing | RHS/BC functions of time; matrices unchanged | rule 3 |

## 7. UQ design

Full interface draft and acceptance tests: [`docs/specs/UQ_WRAPPER_SPEC.md`](docs/specs/UQ_WRAPPER_SPEC.md). Summary:

* **Backbone**: `ParamSpace` (roles, distributions, unit-cube transforms, KL input-field groups) → `Model.evaluate(θ) -> Result` → append-only, resumable `Dataset`.
* **Components** (each behind a small protocol, each testable on synthetic data): DoE (MC, LHS, Sobol/Halton, Morris, Saltelli matrices, sequential augmentation) ·
  field reduction (W-weighted PCA/POD, KLT, space–time POD, input KL) · surrogates (own GP, own sparse PCE, baselines; field surrogate = reducer + regressor with a split error budget) ·
  sensitivity (Morris, Sobol with bootstrap CIs, HSIC, active subspaces, per-node Sobol maps) · calibration (own MAP/Laplace/adaptive MH/ensemble sampler/HMC/tempered SMC/EKI, SBC, surrogate-variance inflation, inverse-crime guard) ·
  robust optimisation (SAA with common random numbers + scipy, CVaR, GP Bayesian optimisation) · multi-fidelity (MFMC/MLMC, co-kriging) · local executor with failure semantics · standard figures.
* **Parameter taxonomy for the cylinder problem** (first pass; priorities to be set by the user): fluid ν (⇔ Re); inflow amplitude/profile/KL-perturbation/pulsation; geometry R, (cx, cy), ellipse aspect/angle, second obstacle, channel height; forcing/BC; numerical nuisance (mesh level, dt).
* **Outputs**: scalars (St, mean/rms C_D & C_L, C_D,max, Δp, recirculation length, onset time) and fields (time-mean, RMS, harmonic amplitudes, phase-locked snapshots; full space–time for a flagged subset). The phase pathology (§5) is handled solver-side by phase-invariant outputs; the UQ library is tested against it synthetically.
* **Size**: ≈ 7,500 lines incl. tests (spec §5).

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

## 10. Work tracks, work packages and milestones

Each WP gets a self-contained spec (inputs, outputs, interfaces, tests, definition of done) before anyone starts. **Nothing below starts without an explicit go.**

### Track S — solver (next todos, after go; solver code frozen until then)

| WP | Content | Why it matters soon | Done when |
|---|---|---|---|
| S1 | Package the prototype (`src/ufe`), `pytest`, config-hash run identity, status codes (CFL blow-up etc.), restart states | everything else builds on it; cheap | one-command toy run; failures reported, not NaN |
| S2 | FE hardening: curved P2 boundary (isoparametric map), verification ladder (Poisson/Stokes MMS, Kovasznay, Taylor–Green), `k`-parametrised spaces | removes the known 2 % geometry error; trust | orders verified; DFG QoIs inside bands on two levels |
| S3 | **Steady Newton solver** + sensitivities + linear stability — **done** (spec + outcome: `docs/specs/S3_SPEC.md`) | smooth UQ slice 1, derivatives | DFG 2D-1 reproduced; Newton quadratic convergence |
| S4 | Case spec + parametric cylinder family: template mesh, **harmonic-extension deformation**, mesh-quality guards, tag registry — **done** (`docs/specs/S4_SPEC.md`, `docs/verification/S4_STUDY.md`) | fixed-length samples for geometry UQ | same connectivity over the parameter box; smooth QoIs on 1-D sweeps (Re, R, cy) |
| S5 | QoI & field extraction: forces, St fit, phase-invariant outputs (mean, RMS, harmonic amplitude fields, phase-locked snapshots), `FieldSpec` with mass matrix — **done** (`docs/specs/S5_S6_SPEC.md`) | what UQ consumes | outputs smooth along a Re sweep |
| S6 | Model adapter implementing the UQ contract (`Model`, `Result`, status) + first real Dataset on `ufe` — **done** (`docs/specs/S5_S6_SPEC.md`, `docs/verification/S6_STUDY.md`) | integration slice | UQ library runs a study on solver data |
| S7 | Efficiency items parked in §2 (only if blocking) | | |

### Track U — UQ library (independent; spec: `docs/specs/UQ_WRAPPER_SPEC.md`)

| WP | Content | Size (LOC) | Depends on |
|---|---|---|---|
| U0 | core: ParamSpace, FieldSpec, Result, Dataset, Model protocol, executor | 700 | — |
| U1 | design (DoE) | 500 | U0 |
| U2 | field reduction (weighted POD/PCA/KLT/space–time/input KL) | 600 | U0 |
| U3 | surrogates (GP, PCE, baselines), field surrogate, validation | 1,200 | U0 |
| U4 | sensitivity (Morris, Sobol, HSIC, active subspaces, field maps) | 800 | U1, U3 |
| U5 | calibration (own Bayesian inference stack) | 1,200 | U3 |
| U6 | robust optimisation | 600 | U3 |
| U7 | multi-fidelity | 700 | U3 |
| U8 | synthetic test beds + example studies | 800 | grows with U1–U7 |
| U9 | standard figures | 400 | U1–U7 |

### Milestones (gates)

* **M0 (done)** prototype, benchmarks, plan.
* **M1 (U0–U3, in parallel with S1–S2)** library core with synthetic-data tests; trusted solver package. *Gate: known-answer tests green; verification ladder green.*
* **M2 (U4, S3–S5)** sensitivity on synthetic fields; Newton + parametric case + invariant outputs. *Gate: smooth 1-D sweeps; analytic Sobol recovered.*
* **M3 (S6 + first study)** end-to-end UQ result on the steady regime with visuals.
* **M4 (U5, unsteady UQ)**, **M5 (U6–U7, multi-fidelity, robust optimisation)**, **M6** cluster executor and harder-physics spike.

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
| Contract drift between parallel tracks / sessions | contract (spec §2) frozen early, changes need orchestrator sign-off; disjoint directories; contract tests on both sides |
| UQ library tuned to synthetic data only | S6 integration slice early (after U0–U3); synthetic beds include the phase pathology and non-uniform mesh weights |

## 12. Open questions (remaining)

1. **Orchestration mode** for Track U (§13): dedicated session started by you, session spawned and monitored by me, or sub-agents inside one session?
2. **Branch policy**: OK to use a separate branch `uq-wrapper` for Track U (merged into `uqfe` after review)?
3. **Parameter priorities** for the first real study (3–5 parameters, steady regime first).
4. **Geometry freedom** for S4: cylinder radius/position only, or ellipse / second obstacle in the first template?
5. **Calibration observables** that are realistic for your engineering case (probes, sub-window fields, integrated forces).
6. **Tooling**: formatter/linter rules, package names (`ufe`, `uqkit` are placeholders), minimum Python (3.11 assumed).
7. The **go** for S-track WP1–2 (package + hardening) and/or the U-track — separate decisions.

## 13. Working mode and orchestration options

What exists in this environment *(capabilities visible, not yet exercised)*:

| Option | How | Strengths | Limits |
|---|---|---|---|
| A. Dedicated session you start | you open a Claude Code session on branch `uq-wrapper` with the spec as the brief | full control, clean context, you see everything | manual hand-offs |
| B. Session spawned and monitored by this one | `create_session` with the spec as prompt, own branch via `outcome_branch`; I poll status/events, can `send_message`, review diffs and run tests | parallel, independent context, I act as integrator | each session is a cold start (spec must be self-contained); branch push rights need your explicit OK; cost |
| C. Sub-agents inside one session | `Agent` tool, background, one per WP with disjoint directories, optionally worktree isolation | cheap fan-out after U0; shared filesystem | reports flow into the orchestrating context; cold start per agent; no cross-agent interaction except via me |

Recommended: **B or A for Track U as a whole, with C used *inside* that session for the parallel WPs (U1/U2/U3 after U0)**; I stay the integrator
(contract owner, reviewer, owner of `pyproject.toml`/`uv.lock`, merges to `uqfe`). Track S stays in this session (it needs the context we built).
Safeguards: disjoint directories, spec §9 working agreement, per-WP short reports, contract tests, nothing merged without passing the suite.

---

## Addendum A — state of plan execution (2026-12-07, written for hand-over; M0–M6 above are unchanged)

**Phasing actually followed (differs slightly from §10):** the UQ library track ran ahead (U0–U3 + an inserted U3.1 GP-hardening step), and an *integration probe*
(an early, throw-away S5/S6 slice) was run **before** S1–S2 and before Stage C. The solver track (S1–S4) has not been started: the solver code is frozen as agreed.

### A.1 Where each milestone stands

| Milestone | Status |
|---|---|
| M0 | done |
| M1 (U0–U3 + S1–S2) | U side **done and independently verified** (156 tests, ruff clean; PCE-Sobol on Ishigami = analytic values; weighted POD = independent weighted SVD; GP calibration fixed in U3.1; decisions D1–D18 signed off, see `uq/docs/DECISIONS.md`, review in `docs/REVIEW_GATE_B.md`). S1–S2 (package, curved boundary, verification ladder) **done** (A.9) → M1 closed (**updated 2026-12-08**) |
| M2 (U4 + S3–S5) | solver side done: S3 (A.12), S4 (A.14, verified A.15), S5 (A.13); U4/U5 tested on real solver data (A.8) (**updated 2026-12-08**) |
| M3 (S6 + first end-to-end study) | **done** on the steady regime with the real adapter `ufe.uq.CylinderModel` (A.13, `S6_STUDY.md`), incl. 5-D geometry campaign (A.14) (**updated 2026-12-08**) |
| M4 (U5, unsteady UQ) | **in progress**: joint steady/unsteady campaign run (128/128 OK), unsteady scalar + field surrogates and Sobol analysis, interactive viewer (A.17); calibration on unsteady data not yet done (**updated 2026-12-08**) |
| M5 (U6–U7) | **started**: U6 spec accepted, U6a (risk measures + SAA) done (A.18); U6 complete (U6a, U6b pieces 1–4, U6-I; A.18); U7 not started |
| M6 | not started |

### A.2 What exists (all on branch `uqfe`)

* `toy/` solver (P2/P1 Taylor–Hood, IPCS, DistMesh-style mesher; DFG benchmark within published bands at two mesh levels), `bench/` (cost/parallelism measurements), `tools/transcript/` (session transcript tool).
* `uq/` solver-independent UQ library `uqkit` (core, exec, design, reduce, surrogate, validation, testing) built by a worker session; spec in `docs/specs/UQ_WRAPPER_SPEC.md`.
* `integration/`: `cylinder_model.py` (the toy solver as a `uqkit.Model`; parameters Ubar, nu, tilt; fixed template mesh), `run_probe.py` (resumable campaigns), `analyze_probe.py`, `make_steady_sweep_gif.py`, `make_cycle_gif.py`, `results/`. Campaign data in `integration/runs/` is git-ignored (regenerate with `run_probe.py`, or ask for a packaged copy).
* Probe regimes: steady (Re ≈ 7–40; Ubar 0.10–0.30, nu 0.75–1.5e-3, tilt ±0.3; dt 2.2e-3), unsteady (Re ≈ 68–139; Ubar 0.75–1.25, nu 0.9–1.1e-3; dt 3e-4, T = 10, averaging window [6, 10]; outputs: phase-invariant QoIs and fields, instantaneous fields at t = 10, and a K = 16 phase-locked cycle with phase 0 at the upward lift zero-crossing), and a stress campaign (dt 7e-4) for real CFL failures.

### A.3 Results so far

* **Steady regime (128/128 runs OK):** out-of-sample Q² ≥ 0.99997 for C_D, C_L, Δp; field Q² ≥ 0.99995 with 6 weighted-POD modes + GP; on 26 fresh solver runs along a Re sweep (13–37) the surrogate matches the solver to ≤ 0.21 % (velocity) / ≤ 0.32 % (vorticity) in the weighted norm (animation `integration/results/p7_steady_sweep_verification.gif`).
* **Findings:** (i) the recirculation length Lr is mesh-noisy (≈ 1e-3 from line interpolation on a P1 mesh): Q² 0.998 but 90 %-interval coverage only 0.72, learned noise does not fix it → needs a smoother QoI definition or an inflated/calibrated error model; (ii) the data contract (`FieldSpec` with template-mesh weights, `Result`/`Status`, resumable `Study`, spawn pools) worked on real solver data with **no change** beyond `Param.nominal`; (iii) two of my own configuration bugs were caught and fixed (too-tight steady convergence tolerance giving false `NO_CONVERGENCE`; stress campaign with T before the averaging window); (iv) old vs new GP are equivalent on the steady data (U3.1 did not regress anything).
* **Unsteady regime / phase-pathology test and the cycle verification animation:** pending at the time of this addendum (to be appended below as A.4 when analysed).

### A.4 Unsteady results (full write-up: `docs/INTEGRATION_PROBE.md`)

* **Phase pathology confirmed on real solver data** (64 runs, Re ≈ 68–139, all OK): field Q² (5-fold, rank 10) — time-mean velocity 0.996, RMS velocity 0.999, time-mean vorticity 0.991, versus **0.014 (velocity) and −0.037 (vorticity) for the instantaneous fields at t = 10** (no skill; 24–34 POD modes needed for a 1e-3 residual vs 5–7). Scalars: St 0.99996, C_D mean 0.9998, C_L rms 0.9985, Δp 1.0000.
* **Cycle surrogate verified against a fresh solver run** at a held-out point (Re = 91): predicted shedding period error −0.0017 %, field error 0.8 % (velocity) / 3.3 % (vorticity), constant over three animated periods (`integration/results/p6_cycle_verification.gif`). Cross-validated cycle Q² 0.9967 at rank 16 (rank saturation not yet explored).
* **Stress campaign**: 16/32 runs blew up, cleanly separated at Ubar ≈ 1.0 (CFL, dt·U ≈ 1e-3) and recorded as `CFL_BLOWUP` rows without disturbing the study — failures-as-data works.
* **Verdict**: the integration test is passed. The data contract needed no change; the U0–U3 stack works end-to-end on real solver data; the S5 output set is now specified by evidence (scalars + time-mean/RMS/16-phase cycle; phase 0 at the upward lift zero-crossing). Caveats: 3 mesh-independent parameters only, interior of the parameter box, Re away from the Hopf bifurcation, ≤ 64 training runs.
* **Phasing note**: this closes the integration probe; the M1 gate still needs S1–S2 (solver package + verification ladder); Stage C and S1–S2 can now be launched in parallel as originally planned.

### A.5 Open decisions and how to resume

1. **Stage C go** (U4 sensitivity → U5 calibration → U6 robust optimisation → U7 multi-fidelity) for the idle UQ worker session; suggested order U4, U5 first.
2. **Solver-track go** (S1–S2: package, curved P2 boundary, verification ladder; then S3 Newton, S4 template mesh + morphing, S5 invariant outputs). Geometry parameters are impossible before S4.
3. Parameter priorities and geometry freedom for the first real study (see §12).
4. A fresh session should read, in this order: this addendum, `docs/REVIEW_GATE_B.md`, `uq/docs/DECISIONS.md`, `docs/INTEGRATION_PROBE.md` (once written), then §3 (lock-in matrix) and §10 above.

### A.6 Working-mode notes

* Sessions: orchestrator = main session (`session_012n3TizQFZE7CkGmfX6yzfv`); UQ worker session `session_012n3Tj1LqTzQUNsxArz9inP` (idle, awaiting Stage C; may have been reclaimed — a new worker can be spawned from the spec and `uq/docs/DECISIONS.md`).
* The repository is **public**: the main (human) transcript is deliberately not committed (`transcripts/local/`, git-ignored; the HTML embeds its own data so it can be re-ingested with `--source old.html`); only the worker thread is exported to `transcripts/shared/`.
* On the user's machine: `unset PYTHONPATH` (the spack view leaks a broken numpy), use the repo `.venv`, `uv pip install -e "uq[test]"`; the machine saturates around 7 independent solver workers (memory-bound).
* The environment's stop hook asks for commit + push at each stop; the user asked to hold pushes of this addendum until the unsteady analysis lands.

### A.7 Update (later on 2026-12-07): Stage C part 1 and the theory document

* **Stage C part 1 (U4 sensitivity, U5 calibration) is done and pushed** by the UQ worker session. The go was typed by the *user* directly in the worker session (14:30 UTC: "Go for Stage C, start with U4–U5 and pause then"); the transcript tool labels that turn **Human** (`origin.kind = human`) and the worker's other turns **Orchestrator**, as designed.
* **Independent verification by the orchestrator:** full `uq` suite passes, ruff clean; Sobol on Ishigami (N = 4096, own run) gives ST = [0.558, 0.443, 0.244] against the analytic [0.558, 0.442, 0.244] and S1 within Monte-Carlo error; calibration on an independently built linear-Gaussian problem (own matrix, closed-form posterior computed outside the library): tempered SMC posterior mean within 0.016 and Laplace within 0.007 of the closed form (posterior sd ≈ 0.20).
* **Decisions D19 (sensitivity) and D20 (calibration) are accepted by the orchestrator**; no contract change requested. Known gaps (from the worker): no correlated inputs, diagonal surrogate-variance inflation, no NUTS, HSIC O(n²), `pce_sobol` without CIs or second order, discrete calibration parameters unsupported.
* **Still paused (awaiting the user's go):** U6 robust optimisation, U7 multi-fidelity. **Solver track S1–S4: not started.**
* **Theory document:** `docs/theory/theory.tex` and `theory.pdf` (22 pages) were produced by a separate session from `docs/specs/THEORY_DOC_SPEC.md`; it has **not** been reviewed by the orchestrator (the spec targeted ≤ 20 pages; the UQ-side mathematics is provisional by design).
* A.5 (open decisions) therefore reads: Stage C part 2 (U6–U7) go; solver-track go (S1–S2, then S3–S5); parameter priorities and geometry freedom for the first real study.

### A.8 Update (evening of 2026-12-07): U4/U5 tested on real solver data; workstation reproduction

* **Unsteady campaign reproduced on the user's workstation**: 64/64 runs OK, 7 workers, 41 min wall (180-315 s per run), consistent with the container results of A.4.
* **U4/U5 integration probe** (`integration/probe_u4u5.py`; figures `integration/results/u4_scalars.png`, `u4_field_sobol_maps.png`, `u5_posteriors.png`, `u5_coverage.png`; numbers in `u4u5_summary.json`). No new design of experiments was needed: given-data methods (PCE-Sobol, HSIC) run on the stored Sobol design, design-requiring methods (MC Sobol, Morris, active subspaces, field Sobol, posterior sampling) on GP / field surrogates of it. A direct solver Saltelli study (N = 32 -> 160 runs, ~1.5 h) remains an option as a reference.
* **Known answers from physics recovered**: Sobol indices and the 1-D active subspace of the dimensionless QoIs follow ln Re = ln(Ubar D / nu); surrogate-based and given-data Sobol agree to ~1e-3; calibration from dimensionless QoIs yields the expected Re = const ridge, adding dimensional QoIs (period, dp) identifies all inputs; all engines agree when started near the MAP.
* **Calibration coverage over 64 leave-one-out truths**: surrogate-variance inflation is essential (without it 90 % coverage drops to 0.12-0.59 when the noise is small compared with surrogate error; with it 0.78-0.95).
* **Weaknesses found** (recorded as open items O1-O3 in `uq/docs/DECISIONS.md`, for the UQ worker): field-surrogate predictive std ignores truncation error (overconfident sensor-based calibration); MCMC engines start from the prior by default (non-convergence on narrow posteriors, correctly flagged by R-hat); ensemble-sampler R-hat/ESS not shown by `Posterior.summary()`.
* **Caveats**: truth runs share the mesh with the training runs (no discretisation error in the synthetic data; a level-1 truth is the next step for a non-trivial inverse-crime test); quick settings (400-2000 SMC particles); 3 parameters only.
* **Repository / environment**: a local `uqfe` branch now tracks `origin/uqfe` (an accidental pull of `origin/uqfe` into local `main` was undone; `main` = `origin/main` again). Root `pyproject.toml` (project `ufe`, `requires-python >= 3.13`; the workstation venv runs Python 3.14) and `uv.lock` are committed: they supersede the Python 3.11 assumption of §12.6.
* **A.5 / A.7 open decisions unchanged**: Stage C part 2 (U6-U7) go, now possibly preceded by a short U3/U5 fix round for O1-O3; solver-track go (S1-S2, then S3-S5); parameter priorities and geometry freedom for the first real study.

### A.9 Update (2026-12-07, evening): S1–S2 done (solver package `ufe`, FE hardening, verification ladder)

* **Go given by the user** for S1–S2. Spec and outcome: `docs/specs/S1_S2_SPEC.md` (§7 = outcome). Prototypes `toy/`, `bench/`, `integration/` untouched.
* **S1**: `src/ufe` (mesh with string tags and exact curves, P1/P2 spaces, affine/isoparametric geometry, `Qᵀ W Q` forms, Taylor–Hood operators,
  IPCS with tagged BCs and restart state, coupled steady Picard–Oseen solver, QoIs, case family `cylinder_channel`, runner + CLI). Regression:
  identical to the prototype to round-off on its mesh, same speed. Run identity = canonical-JSON sha256 (equal to uqkit's); `Status` codes mirror uqkit
  (contract test). `uv sync` now installs `ufe` + `uqkit` (root `pyproject.toml` has a build system; uqkit is a path source of the dev group).
* **S2**: verification ladder green (orders as theory, report `docs/verification/S2_VERIFICATION.md`); DFG reference intervals and 2D-1 spectral values
  **checked at the source** (`src/ufe/cases/dfg_reference.py`). Isoparametric level 2 (new, ≈ 9k cells): all DFG 2D-1/2D-2 quantities inside the
  intervals, 2D-1 within 0.06 % of the reference. Level 1: 2D-2 inside, 2D-1 Δp 0.3 % high. Level 0: lift-type outputs ~2 % off.
  **Finding**: the level-0 lift error is spatial resolution, not the polygonal cylinder and not dt (the prototype README was wrong on this).
* Tests: 36 fast (~25 s) + 5 slow DFG tests (`pytest -m slow`); ruff clean.
* **M1 gate**: U side done (A.1); S side (S1–S2) now done → **M1 can be closed** after the user's review.
* Open decisions (A.5 updated): S3–S5 go (Newton, template mesh + morphing, invariant outputs) and/or U6–U7; which mesh level the first real
  UQ study uses (level 0 vs level 1, or both as a fidelity axis); rotational IPCS only if pressure outputs require it.

### A.10 Hand-over for the next session (S3), 2026-12-07 late evening — supersedes the reading list of A.5 and the setup line of A.6

* **State**: `uqfe` at the commit that adds this section; working tree clean. M1 can be closed once the user has reviewed S1–S2 (not yet stated).
  The theory companion (`docs/theory/theory.tex/.pdf`, 24 pp) was updated for S1–S2 by a subagent and reviewed by the orchestrator
  (builds clean; 13 new code-consistency checks against `src/ufe` pass); rotational IPCS / BDF2 / OIFS are tagged "Planned: on demand".
* **Accuracy of the mesh levels** (relative to level 2; `docs/verification/DFG_RESULTS.md`): level 0 ≈ 0.03–0.15 % on C_D and Δp, ≈ 0.9 % on St,
  ≈ 2 % on lift; level 1 ≈ 2× the cost of level 0; level 2 inside all DFG intervals. Δp-type point values carry mesh noise of a few 1e-3 on levels 0–1.
* **Setup on the workstation**: `unset PYTHONPATH; uv sync` (installs `ufe` and `uqkit` editable + pytest/ruff); `.venv/bin/python -m pytest` (fast,
  ~25 s), `-m slow` (DFG, ~8 min), `.venv/bin/python -m pytest uq/tests`; the machine saturates around 7 solver workers. The session ran as a local
  CLI session (no cloud orchestrator); the local transcript is appended with `tools/transcript/transcript.py ingest --thread main` + `render`
  (git-ignored, see `tools/transcript/README.md`).
* **Reading order for a fresh session**: A.9–A.10 → `docs/specs/S1_S2_SPEC.md` (§7 outcome) → `README.md` → `docs/verification/S2_VERIFICATION.md`
  and `DFG_RESULTS.md` → `src/ufe/solvers/steady.py` and `src/ufe/cases/cylinder_channel.py` → theory doc §4.6–4.7 → §10 (S3 row) above.
* **S3 starting points** (spec to be written first, per §10): `SteadyNS` already assembles the Oseen blocks `nu K + C(w)`, `-Dᵀ`, `-D` with
  Dirichlet elimination and natural (do-nothing) outflow; Picard needs ~24 iterations on DFG 2D-1. Newton adds the reaction block `(u · grad) w`
  (Jacobian of the convective term), needs a sensible start (Stokes / Picard steps / continuation in Re), and must show quadratic convergence and
  reproduce DFG 2D-1 (`tests/test_dfg.py` gives the target values). Optional S3 extension: the linear-stability eigenproblem around the steady
  state (critical Re of the Hopf bifurcation ≈ 47, literature value to verify) as a low-fidelity model. Keep failures as `Status.NO_CONVERGENCE`.
* **Small known gaps** (not blocking): the inverse isoparametric map (`ufe.qoi._inverse_map`) does not report non-convergence; uqkit open items
  O1–O3 (`uq/docs/DECISIONS.md`) await a decision; `integration/` still runs on `toy/` (moves to `ufe` in S6).
* **Open decisions for the user**: S3 go (and S4–S5 order); U6–U7 go, possibly after an O1–O3 fix round; mesh level(s) of the first real UQ study.

### A.11 S3 spec drafted (2026-12-07, late evening)

* `docs/specs/S3_SPEC.md`: S3a Newton (+ damping, Picard warm-up, continuation in Re), S3b forward sensitivities
  (ν, Ubar, tilt → state, C_D, C_L, Δp, L_a), S3c linear stability (shift-invert eigenproblem, `critical_reynolds`, IPCS
  growth-rate cross-check). **Go given for S3a + S3b + S3c**; decisions below accepted as recommended.
* Pre-spec probe `benchmarks/s3_probe.py` *(measured)*: Jacobian exact (FD 1e-14), Newton 5 iterations / order 2.0 on
  DFG 2D-1 on levels 0–2, solve ≈ 4× faster than Picard (setup, 2.3 s on level 0, now dominates a steady run);
  **Re_c ≈ 48.7 / 48.8 / 48.9 on levels 0 / 1 / 2** (Re = Ubar D/ν, this confined geometry; not the unconfined 47
  quoted in §5 and the theory document), St at onset ≈ 0.267;
  eigen-solve 3 / 5 / 13 s with BLAS threads pinned (unpinned concurrent processes: 10× scatter).
* Decisions accepted (spec §10): scope (S3c in or out), config schema bump `ufe.run/2` (all hashes change once),
  Newton as the steady default, policy for steady states above Re_c (`OK` + `stable = False`).

### A.12 S3 done (2026-12-07, night) — hand-over

* **Done** (spec §11 = outcome; results `docs/verification/S3_RESULTS.md`, `benchmarks/s3_study.py`): Newton default for
  steady runs (4 iterations, order 2, ≈ 4× faster than Picard on the solve; Picard kept), globalisation (line search,
  Picard steps, continuation in Re: `ufe.solvers.continuation`); forward sensitivities of C_D, C_L, Δp, L_a and fields with
  respect to ν, Ubar, tilt (`ufe.solvers.sensitivity`, one back-solve per parameter, FD-verified); linear stability
  (`ufe.solvers.stability`: shift-invert eigenpairs, `critical_reynolds`, CLI `python -m ufe critical-re`).
  Config schema `ufe.run/2` (v1 configs still read; all hashes changed once). Steady runner outputs: `iterations`,
  `stages`, `residual`, `d{q}_d{θ}`, `lambda1_re/im`, `stable`, `St_lin`; `steady.npz` fields with `save_fields`.
* **Key numbers**: **Re_c = 48.68 / 48.76 / 48.92** on levels 0 / 1 / 2 (Ubar-based; 73.0–73.4 in the U_max convention),
  St_c ≈ 0.267; IPCS growth rate at Re 55 matches the eigenvalue to 4e-4 (frequency 6e-5). PLAN §5's "Re_c ≈ 47" is the
  unconfined value; for this geometry use ≈ 48.9. Literature value for this exact geometry not verified at the source.
  Steady level-0 sample: 1.3 s in a warm worker, 5.2 s in a fresh process (→ long-lived workers in S6).
* **Tests**: fast 53 (~50 s, BLAS threads pinned in `conftest.py`), slow 20 (~9 min) all green; ruff clean.
* **Theory document**: S3 update delegated to a subagent and reviewed by the orchestrator, committed separately if it
  lands after this commit.
* **Open decisions for the user**: S4–S5 order (template mesh + morphing, invariant outputs) and/or U6–U7 (possibly after
  the O1–O3 fix round); mesh level(s) of the first real UQ study; regime boxes for the first study given Re_c ≈ 48.9
  (steady ≤ 45 with Newton + gradients, unsteady ≥ 55).

### A.13 S5 and S6 done on feature branch `feat/s5-s6` (2026-12-07, night)

* **Authorship**: S5 and S6 were built by a Gemini "Neon" session (evening of 2026-12-07).

* **Done** (spec + outcome `docs/specs/S5_S6_SPEC.md`; study report `docs/verification/S6_STUDY.md`, `benchmarks/s6_steady_study.py`):
  * **S5**: consistent P1 mass matrix `M1` on `TaylorHoodOperators`; `FieldGrid` / `field_grid`, 2-pass zero-crossing
    refinement (`lift_crossings`), complete-period `unsteady_qois`, `fit_phase_cycle` / `evaluate_phase_cycle` (complex
    harmonics + K-phase limit cycle), `OnlineFieldStats`; schema bumped `ufe.run/3` (`/1` and `/2` still readable);
    runner persists/reloads `fields.npz` and maps missing shedding to `Status.NO_CONVERGENCE`; per-process operator
    caching in `ufe.cases.cylinder_channel`.
  * **S6**: `ufe.uq.CylinderModel` implementing `uqkit.core.Model` (`steady` + `unsteady`, `level0/1/2` fidelities,
    consistent `M1` or lumped `m1`, picklable for `spawn` pools, exact S3 analytic scalar + field `gradient()` wired
    into `uqkit.calibrate.ForwardMap`, zero `uqkit` import in core `ufe`).
* **End-to-end steady study (`S6_STUDY.md`)**: 64/64 OK level-0 Newton runs in **21.5 s** on 6 warm workers (1.56 s/run);
  5-fold CV $Q^2 \ge 0.99985$ on all scalars and $\ge 0.99996$ on all fields (`vel`, `p`, `omega`, consistent `M1`, rank 6);
  S3's exact P2 `La` achieves $Q^2 = 0.999987$ and 90% coverage `1.000` (P1 interpolation noise gone); $C_D$ active
  subspace matches exact S3 gradients to **0.724°**; non-inverse-crime calibration against a **`level1`** truth gives
  agreement to 4–5 digits between level-0 GP SMC (1.4 s) and direct level-0 FE Laplace with exact S3 Jacobians (45.7 s).
* **Tests**: 66 fast `ufe` tests green, `ruff` clean. Note for Track U: `uqkit.calibrate.optim.laplace` evaluates
  `target.logpdf_z(Z)` on all `n_samples` Laplace draws (expensive on direct FE models unless `n_samples` is small).
* **Remaining**: U6–U7 (and optional O1–O4 fix round), unsteady geometry UQ campaign on demand, merging `feat/s5-s6`
  into `uqfe` after review.

### A.14 S4 done on feature branch `feat/s5-s6` (2026-12-08) — core solver track S1–S6 complete

* **Authorship**: S4 was built by a Gemini "Carbon" session (morning of 2026-12-08); see the provenance note below.

* **Done** (spec + outcome `docs/specs/S4_SPEC.md`; study report `docs/verification/S4_STUDY.md`,
  `benchmarks/s4_geometry_study.py`):
  * **Curves & provenance (`ufe.mesh.core`)**: `Ellipse(cx, cy, rx, ry, angle)` with exact closed-form parametric
    chord-midpoint projection and safeguarded Newton distance ($O(h^4)$ isoparametric P2 area verified); `Mesh` tracks
    `template_id` across morphed samples while keeping all existing `Circle` `mesh_id` digests bit-identical.
  * **Stiffened harmonic-extension morphing & guards (`ufe.mesh.morph`)**: pre-factorised P1 `HarmonicMorpher` on
    $\Omega_0$ with obstacle-facet distance stiffening $\kappa(\mathbf{x}_0) = 1 + \ell_0 / \max(d_{\text{obs}}, d_{\min})$
    (17 ms setup once per worker, **0.32 ms/sample** solve; optional `wall_slide=True`), analytic rotated-ellipse
    clearance guard, and `MeshQuality` checks (`min_angle_deg >= 10°`, `min_det_ratio >= 0.05` across quadrature + P2
    nodes on curved cells) mapping violations to `Status.MESH_FAIL`.
  * **Declarative case spec & tag registry (`ufe.cases.spec`, `cylinder_channel`)**: `TagSpec`, `ParamSpec`, `CaseSpec`,
    `register_family`; parametric geometry `(L, H, cx, cy, R, aspect, angle)` (`D = 2R`, $r_x = R\sqrt{\text{aspect}}$,
    $r_y = R/\sqrt{\text{aspect}}$); schema bumped `ufe.run/3` → `ufe.run/4` (`/1..3` readable); `ufe.uq.CylinderModel`
    extended to all 7 geometry + 3 physics parameters (template-mesh `FieldSpec`s; `ForwardMap` central-FD fallback when
    geometry parameters are calibrated).
* **Key results (`S4_STUDY.md`)**:
  * Morphed (`nv = 1,568` fixed) vs fresh DistMesh (`nv = 1,497..1,618` varying) across `R ∈ [0.038, 0.065]` agrees to
    **$\le 0.018\%$** on $C_D$ and **$\le 0.075\%$** on $L_a$.
  * S3 linear stability on S4 morphed meshes measures the Hopf bifurcation shift with obstacle aspect ratio:
    `aspect = 0.80 → Re_c = 39.99`, `aspect = 1.00 → Re_c = 48.68`, `aspect = 1.30 → Re_c = 64.92` (fixed an inner
    secant-shift `n_eig=1` residual check in `critical_reynolds`).
  * 5-D `(Ubar, R, cy, aspect, angle)` steady campaign: **64/64 OK in 32.1 s** on 6 warm workers (`2.71 s/run`);
    consistent-`M1` template-mesh field surrogates (rank 8) achieve 5-fold CV $Q^2 =$ **0.9982** (`vel`), **0.9959**
    (`p`), **0.9879** (`omega`); scalar $Q^2 =$ **0.9975** (`dp`), **0.9937** (`cd`), **0.9914** (`La`), **0.9223**
    (`cl`, `cov90 = 0.953`, interaction between `aspect` and `angle` captured by total Sobol indices); wide-box stress
    test records `9/16 OK` and `7/16 MESH_FAIL` cleanly as data.
* **Tests & companion theory**: 72 fast `ufe` tests green, `uqkit` suite green, `ruff` clean; `docs/theory/theory.tex`
  (and `theory.pdf`) + Part 4 of `docs/theory/checks/code_consistency.py` updated for S4.
* **Provenance & verification (RESOLVED, see A.15 — verification passed)**: S4 was implemented by a separate (Gemini) session that ran out of quota during
  its own verification pass. The results and test/lint statuses above are as that session reported them; nobody has
  re-run them independently yet. **A final verification pass is warranted before merging into `uqfe`.** It should
  re-run the fast `ufe` and `uqkit` suites and `ruff`, re-run `benchmarks/s4_geometry_study.py` against the
  `S4_STUDY.md` figures, run `code_consistency.py` Part 4, check that the `ufe.run/1..3` configs still load, and check
  that the `Circle` `mesh_id` digests have not changed.

### A.15 Independent verification of S4 (2026-12-08) — passed

Re-run from a clean `uv sync` on `feat/s5-s6` (HEAD 715ad7a):

* `ufe` fast suite **72 passed** (21 slow deselected), `ruff` clean.
* `benchmarks/s4_geometry_study.py` reproduces `S4_STUDY.md`: Re_c = 39.994 / 48.681 / 64.922 (aspect 0.8 / 1.0 / 1.3);
  64/64 OK; scalar CV Q² cd 0.9937, cl 0.9223, dp 0.9975, La 0.9914; field Q² 0.9982 / 0.9959 / 0.9879; wide box 9/16 OK +
  7/16 `MESH_FAIL`. Only timing differs (5.0 s/run vs 2.71 s/run: slower machine); the report figures were left as committed.
* `docs/theory/checks/code_consistency.py` Part 4 passes (Ellipse projection 5e-17, morpher translation 1.6e-16,
  same connectivity/template_id, min angle 24.8°, det ratio 0.686).
* `ufe.run/1..3` configs load (`test_s4_morph.py`); level0/level1 `Circle` `mesh_id` digests are **bit-identical** to the
  pre-S4 commit b18a27c (`9306e9c65c08df00`, `7f6e05a6310f1aa5`).
* `uqkit` suite (run from the root env): all pass except `uq/tests/test_surrogate_gp.py::test_baselines_competitive_on_smooth_function`,
  a pre-existing fragile test (central FD at h=1e-6 on gradients of magnitude ~1e3 gives abs error ~1e-2; the analytic
  gradient agrees at h=1e-4 to ~1e-7 relative). Not an S4 regression; fix by loosening/step-scaling the test (O-round).
  Note: running pytest from inside `uq/` uses an unsynced env and fails at collection; run from the repo root.

Verdict: S4 is cleared for merging `feat/s5-s6` into `uqfe`.

**Next steps (as of 2026-12-08):**
1. Merge `feat/s5-s6` into `uqfe` (S4 verified; the only open item is the fragile finite-difference tolerance in
   `uq/tests/test_surrogate_gp.py::test_baselines_competitive_on_smooth_function`, to be fixed in the O1–O4 round).
2. U6–U7 (remaining UQ-library work) and the optional O1–O4 fix round.
3. Unsteady geometry UQ campaign on demand (regime boxes: steady ≤ 45, unsteady ≥ 55 given Re_c ≈ 48.9 for the circle).
4. Reminder: run `pytest` from the repo root (not from `uq/`), and do not commit `uq/uv.lock` (root `uv.lock` only).

### A.16 Joint steady/unsteady campaign set-up (2026-12-08)

* **Design** (`benchmarks/campaign_design.py`, `campaign/design_stability.csv`): 128-point LHS (seed 0) over
  Ubar ∈ [0.2, 1.1], ν ∈ [0.9, 1.1]e-3, tilt ∈ ±0.3, R ∈ [0.040, 0.060], cy ∈ [0.16, 0.25], aspect ∈ [0.8, 1.25],
  angle ∈ ±0.3 (level0). Every point labelled by the sign of Re λ₁ (steady Newton + S3 linear stability): 128/128 OK,
  **46 stable / 82 unstable**, Re 18.6–60.6 / 43.5–122.9 (overlap 43.5–60.6: geometry moves Re_c); 20 points have
  |Re λ₁| < 0.3. 326 s on 4 workers.
* **Runner** (`benchmarks/run_campaign.py`, resumable, `--workers 6`): stable → steady run; unstable → unsteady run with
  T, t_avg, dt and snapshot schedule from λ₁ (period P = 2π/Im λ₁, t_sat = 1 + 8/Re λ₁, T = min(40, t_sat + 12 P)); stores QoIs +
  phase-invariant fields + a transient record (1 per 0.5 time units) + a cycle window (24 per period over the last 3
  periods): ≈ 3 MB per unsteady run. 6 near-critical points (17, 29, 31, 49, 83, 124) cannot saturate within T = 40 and are
  flagged `t_avg_ok = False`; raise `--max-T` or treat them as suspect. Estimated cost ≈ 2.9 CPU-h (~30 min on 6 workers).
* **Code**: `OutputConfig.snapshot_times` (snapshots at the nearest step to each requested time), schema `ufe.run/5`
  (`/1..4` still readable; config hashes change with the new field), test `test_snapshot_times_hit_nearest_steps`.
  73 fast tests, ruff clean. `tools/smoke.py` = quick local install check with contour plots.
* **Not yet run**: the campaign itself. Pipeline smoke-tested on 2 steady + 2 unsteady points (level0, T = 7).

### A.17 Joint campaign run, analysis, renderer and interactive viewer (2026-12-08)

* **Campaign run** on the user's workstation (A.16 design and runner): **128/128 OK** (46 steady, 82 unsteady). The 6 near-critical
  points predicted in A.16 (17, 29, 31, 49, 83, 124) have only 2 complete periods in their window (49 also `cl_growth` = 1.15):
  flagged as suspects and left out of training by default. Campaign data stay local (`campaign/` is git-ignored).
* **Analysis** (`benchmarks/campaign_analysis.py`, report `docs/verification/CAMPAIGN_ANALYSIS.md`; figures regenerated into
  `campaign/analysis/`). Reads `campaign/runs/*` directly (`results.csv` only holds the last runner invocation), works on partial
  campaigns, de-duplicates smoke runs. Main results:
  * **Regime map** from the design labels: GP of Re λ₁ over the 7-D box, CV Q² 0.9965, regime sign correct for 128/128 points;
    neutral surface Re_c ∈ [36, 73] over the box; DFG circle 48.70 via the GP vs 48.68 from S3 directly. Sobol indices of Re_c
    (Saltelli on the vectorised GP neutral surface): aspect 0.62, R 0.30, cy 0.10, tilt 0.04, **ν 0.001** (physics check: Re_c
    depends on geometry and inflow only). A first PCE estimate (degree 4, 6-D, 128 samples) overfitted and gave ν 0.44: replaced.
  * **Steady** (46 runs in 7-D): Q² cd 0.994, dp 0.992, La 0.992, **cl 0.868** (tilt × aspect × angle interaction, too few
    points); fields vel 0.996, p 0.991, ω 0.981 (rank 8). Results identical to 5 digits between the container and the workstation.
  * **Unsteady** (76 runs): Q² St 0.994, cd_mean 0.993, cl_rms 0.984, dp_mean 0.996 (cov90 0.88–0.92); fields vel_mean 0.990,
    vel_rms 0.980, ω_mean 0.972, ω_rms 0.959, 16-phase velocity cycle **0.927** (rank 10, POD tail 4 %: truncation-limited). Worst
    field points 10 and 21: aspect 1.23 corner, weakly unstable (Re λ₁ 0.27 / 0.37), i.e. the √(Re − Re_c) amplitude law.
    Sobol: St ← R 0.58 (blockage) + Ubar 0.38; cd_mean ← aspect 0.57; dp_mean ← Ubar 0.97. Suspects vs the surrogate of the
    others: |z| < 2 except cd_mean of 83 (2.8), 31 (2.2) and St of 124 (−2.1).
  * **Linear vs nonlinear**: St/St_lin 1.003 near onset → 1.15 far above (expected); envelope growth rate fittable for 9/82 runs
    only (strongly unstable points saturate during the inflow ramp), median error 25 %: a weakness of the envelope fit, not of the
    solver (A.12 matched IPCS growth and eigenvalue to 4e-4); Landau fit with one slope R² 0.49 (constant varies with geometry).
  * **Across the bifurcation**: one GP of the time-mean drag over both regimes beats the regime-split pair (Q² 0.9977 vs 0.9958):
    the mean drag is continuous at the Hopf point. The kink test belongs to fluctuation QoIs (cl_rms = 0 on the stable side).
* **Renderer** (`tools/render_campaign.py`, wraps `tools/render_fields.py` / `render_snapshots.py`, which gained optional
  `--nondim`, fixed colour limits, frame selection, crop): per design point `i{iii}_fields.png`, `_history.png` (C_D, C_L(t), averaging
  window), `_cycle_omega.gif` (last 3 periods, 72 frames), optional `_transient_*.gif`; campaign-wide **dimensionless** colour scales
  (u/Ubar, p/Ubar², ωD/Ubar; signed vorticity at the 90th percentile so the wake is visible); `campaign/viewer/manifest.json`.
* **Interactive viewer** (`tools/export_viewer_model.py` → `campaign/viewer/model.js`; page `tools/viewer/index.html`, plain HTML/JS,
  WebGL, opens from file://): sliders on the 7 parameters (optional ±25 % extrapolation), regime classifier (Re λ₁ ± 2σ, P(unsteady),
  Re_c at the current geometry, auto / forced regime with warnings), per-regime scalar GPs (± 2σ, LOO Q²), field surrogates
  (weighted POD + shared-kernel GP; steady |u|, p, ω; unsteady animated 16-phase vorticity cycle, mean/rms |u| and ω) drawn on the
  **predicted morphed mesh** (POD + GP of vertex coordinates over R, cy, aspect, angle), optional GP-std field, design map shaded
  by the predicted regime, solver images of the nearest run. Every exported GP is re-evaluated with the viewer's formulas and
  checked against uqkit (worst relative difference 2e-10). Tested headless on a smoke campaign; the full-campaign export runs on the
  workstation.
* **Next steps** (proposed, not started): (1) re-run the 6 suspects with `--max-T 80`; (2) onset-aware surrogate inputs
  (Re λ₁ or Re − Re_c(geometry) and a √ feature) to fix the near-onset failures and model cl_rms across both regimes;
  (3) rank sweep for the cycle fields (10 → 16 → 24); (4) fix or drop the envelope growth-rate diagnostic; (5) calibration (U5)
  on unsteady data, then U6–U7.

### A.18 U6 spec accepted, U6a done (2026-12-08)

* Spec `docs/specs/U6_SPEC.md` (robust optimisation): risk measures, common-random-number SAA, surrogate SAA with
  risk-aware infill, constrained noisy BO, cost table (§7: direct SAA on unsteady runs is infeasible, ~190 CPU-h;
  surrogate SAA seeded by the A.16 campaign ≈ 110 new runs). **All defaults of §11 accepted by the user; U6a first.**
* **U6a implemented** in `uq/uqkit/robust/` (risk measures with weight gradients, `RobustProblem` with roles /
  cache / failure policies, `saa_solve`, `evaluate_risk`, `tradeoff_sweep`); 52 tests (`uq/tests/test_robust_*.py`)
  green in a few seconds, ruff clean; known optima reproduced (spec §12). Decisions: `uq/docs/DECISIONS.md` D21.
  Full `uqkit` suite: all green except the pre-existing fragile FD test noted in A.15.
* **Next**: U6b (GP `return_cov`, `surrogate_saa`, `bayes_opt`; spec §4.2–4.3, tests T7–T9), then the integration
  study U6-I (spec §10: minimise CVaR₀.₉ of mean drag over aspect/angle, P(shedding) ≤ 5 %, seeded by the campaign).
* **U6b pieces 1–2 done (2026-12-08)**: GP predictive covariance + posterior paths, `surrogate_risk` (D22–D23, spec §13);
  9 tests; figures `docs/verification/u6b_*.png`. Finding: CVaR intervals need the joint covariance, and an unbounded
  uncertain input needs the GP in Gaussian coordinates (proposed for `surrogate_saa`). Next: pieces 3 (`surrogate_saa`)
  and 4 (`bayes_opt`).
* **U6b piece 3 done (2026-12-08)**: `surrogate_saa` with risk-aware infill and Gaussian-coordinate warping of unbounded
  inputs (D24, spec §14); 6 tests; figures `docs/verification/u6b_ssaa_*.png`. Tail test problems: 26–68 model runs
  instead of 40,000–106,000 for direct SAA, regret ≤ 0.004. Note for U6-I: a `Dataset` initial design is only usable
  for rows whose non-joint parameters equal `fixed`/nominal, so campaign parameters that varied (e.g. R) must be
  declared DESIGN or UNCERTAIN, not fixed. Next: piece 4 (`bayes_opt`) or U6-I directly.
* **U6-I done (2026-12-08)**: robust drag element on the cylinder (spec §15, D25): max CVaR₀.₉ lower tail of c_D s.t. P(shed) ≤ 5 %, seeded with the 128 campaign points; 32 new runs to converge, true P(shed) 4.7 % at the robust optimum vs 42 % for the nominal optimum. Next: `bayes_opt` (U6b piece 4) or U7.
* **U6b piece 4 done (2026-12-08)**: `bayes_opt` (D26, spec §16), constrained log-EI with "crn" (exact SAA solver) and "fresh" (noisy, targets the true risk) sampling; T7 Branin/Rosenbrock 5/5 seeds; 9 tests; figures `docs/verification/u6b_bo_*.png`. U6 complete; next: U7.

### A.19 O1–O4 and fragile GP test resolved (2026-12-08)

* **Fragile FD test** (`uq/tests/test_surrogate_gp.py::test_baselines_competitive_on_smooth_function`): central FD step changed from `h = 1e-6` to `h = 1e-4`.
* **O1 (`FieldSurrogate` truncation variance, `uq/uqkit/surrogate/field.py`, D17)**: `fit()` stores `truncation_var_ = mean((X - decode(encode(X)))^2, axis=0)`; `predict_field(return_std=True, include_truncation=True)` adds it to the regression variance by default (`include_truncation=False` opts out). Updated `test_predict_field_std_and_energy_rank` and added `test_predict_field_std_includes_truncation_at_low_rank` in `uq/tests/test_surrogate_field.py`.
* **O2 (MCMC `x0="map"` default, `uq/uqkit/calibrate/_util.py`, `mcmc.py`)**: `initial_points` supports `x0="map"` (1e-2 Gaussian ball around `map_estimate`) and `x0="prior"`/`None`; `adaptive_metropolis`, `ensemble_sampler`, and `hmc` now default to `x0="map"`.
* **O3 (`ensemble_sampler` diagnostics, `uq/uqkit/calibrate/result.py`)**: `Posterior.summary()` falls back to `diagnostics["rhat"]` and `diagnostics["ess"]` when `chains is None`, surfacing per-parameter `rhat` and `ess` in `summary()` and `str(post)`.
* **O4 (`laplace` bulk `logpdf_z`, `uq/uqkit/calibrate/optim.py`)**: added `eval_logp: bool = False` to `laplace`; by default `logp` is `NaN` of shape `(n_samples,)` instead of evaluating `target.logpdf_z(Z)` on all draws.
* **Verification**: `uq/docs/DECISIONS.md` updated (D17, O1–O4 resolved); regression tests added in `uq/tests/test_calibrate_engines.py` (`test_narrow_posterior_map_start_and_laplace_eval_logp`, `test_ensemble_sampler`); `ruff check uq/` clean and `pytest uq/tests` **308 passed** in 92.03 s.

### A.20 `_inverse_map` fix, `--max-T 80` campaign re-run, and unsteady U5 study (2026-12-08)

* **`ufe.qoi._inverse_map` (`src/ufe/qoi.py`, `tests/test_qoi_s5.py`, commit `34a2ed4`)**: raises `RuntimeError` on Newton non-convergence, singular Jacobian, or non-finite coordinates; `locate` catches per-candidate failures and raises `RuntimeError` if all candidates fail. Added `test_inverse_map_reports_non_convergence`; `ruff` clean, `pytest` 74 passed (21 slow deselected).
* **Campaign `--max-T 80` re-run (`campaign/analysis/REPORT.md`)**: 4 of the 6 former suspects (`29, 31, 49, 124`) saturated cleanly (`t_avg_ok = True`, `cl_growth ≈ 1.000001–1.000003`); `17` and `83` (`Re λ₁ = 0.046, 0.070`) remain at `n_periods = 2.0`. Training unsteady runs increased `76 → 80`, improving 5-fold CV $Q^2$ across all unsteady outputs (`St 0.9963`, `cl_rms 0.9860`, `vel_mean 0.9914`, `vel_rms 0.9827`, `omega_rms 0.9643`, `vel_cycle 0.9367`).
* **Unsteady U5 calibration study (`benchmarks/u5_unsteady_study.py`, `campaign/u5_unsteady/REPORT.md`, 13.3 s)**:
  * **O1 on 8 wake probes (`vel_mean`, rank 10, 5-fold CV)**: without truncation variance `rms_z = 2.251`, `max|z| = 11.49`, `cov90 = 0.641`; with truncation variance `rms_z = 1.266`, `max|z| = 6.59`, `cov90 = 0.834`.
  * **7-D held-out calibration (design id 24, position 15 in the clean list, `tempered_smc`)**: adding 8 wake probes to `(St, cd_mean, cl_rms, dp_mean)` shrinks posterior `sd` across all 7 parameters (e.g. `Ubar` `0.0180 → 0.0045`, `R` `0.0040 → 0.0010`, `cy` `0.0219 → 0.0035`) with all 7 truths inside 90% CIs.
  * **4-D subset `(Ubar, R, cy, aspect)`, all 5 engines**: `laplace` misses `cy` (90% CI excludes the truth, `z_err = -1.97`); `tempered_smc`, `adaptive_metropolis`, `ensemble_sampler` and `hmc` contain all 4 truths. The chain engines are **not converged** at the current budgets (`adaptive_metropolis` max R-hat 1.037 / min ESS 90, `ensemble_sampler` 1.288 / 30, `hmc` 1.051 / 44, against the report's threshold R-hat ≤ 1.05, ESS ≥ 100), so their coverage is not reliable; the ensemble sampler in particular needs a longer run. R-hat and chain ESS are now reported as n/a for `laplace` and `tempered_smc` (previously defaulted to 1.000 and the sample count), with the Kish weight ESS shown separately. Optional `--level1` flag included for non-inverse-crime truth runs (not yet exercised).
  * **Caveat**: every coverage statement above comes from a **single held-out run**, so it is an anecdote, not a coverage test. A calibrated claim needs repeated held-out runs (e.g. leave-one-out over the 80 runs) and an empirical coverage rate; this is done for the 7-D SMC calibration in A.21.

### A.21 U5 posterior visualizations and leave-one-out calibration validity (2026-12-08)

* **Refactor (`benchmarks/u5_unsteady_study.py`)**: target construction moved to `build_heldout_targets()` (any held-out run, adjustable `rel_noise`) and `run_engines_4d()`; `CombinedTarget` at module level without the unused FD `grad_z`. Output is identical to the pre-refactor run.
* **New `benchmarks/u5_posterior_viz.py`** (full run 1024 s, outputs in `campaign/u5_unsteady/`, `VIZ.md`, `viz_summary.json`): corner plot of the 7-D posteriors (`fig_corner_7d.png`), 4-D engine marginals and 90% intervals (`fig_engines_4d.png`), MCMC chain traces (`fig_traces_4d.png`), posterior predictive checks on scalars and wake probes (`fig_ppc.png`), contraction vs assumed noise (`fig_contraction.png`), and leave-one-out validity (`fig_loo.png`).
* **LOO over all 80 clean unsteady runs (7-D `tempered_smc`, 800 particles, surrogates refitted without each held-out run)**: pooled 90% coverage **0.911** (scalar only) and **0.900** (scalar + 8 wake probes); coverage tracks nominal at every level 0.05–0.95, within the 95% binomial band; PIT histograms roughly flat. Per-parameter 90% coverage 0.86–0.95 (scalar only) and 0.88–0.93 (scalar + wake).
* **Accuracy**: median |posterior mean − truth| / box width falls from scalar only to scalar + wake for every parameter: `Ubar` 0.015 → 0.005, `nu` 0.131 → 0.064, `tilt` 0.226 → 0.056, `R` 0.131 → 0.034, `cy` 0.231 → 0.024, `aspect` 0.042 → 0.018, `angle` 0.250 → 0.084. With scalars alone, `tilt`, `cy`, `angle`, `R` and `nu` keep posterior sd near the prior sd (≈ 0.29 box widths): coverage there is honest only because the posterior is close to the prior.
* **Contraction (design id 24, assumed noise 10% → 0.1%)**: scalar + wake posterior sd stops shrinking below ≈ 0.3%, set by surrogate variance (data are noiseless); the posterior mean stays within 1 sd of the truth for all 7 parameters at every level.
* **Engine sensitivity**: importing the viz module perturbs floating-point results at the 1e-11 level; the ensemble sampler's diagnostics move from max R-hat 1.288 / min ESS 30 to 1.306 / 39 and HMC's from 1.051 / 44 to 1.056 / 45. This is further evidence that these chains are not converged; AM is unaffected beyond the 10th digit.
* **Limits**: truths are level-0 runs, the same solver the surrogates are trained on, so this validates the surrogate uncertainty and the posterior machinery, not model discrepancy (the untested `--level1` path is the check for that). Noise is assumed in the likelihood only. The LOO covers `tempered_smc`; the 4-D MCMC convergence issues in A.20 remain open.

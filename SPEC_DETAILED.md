# SPEC (detailed): owned 2D FE Navier–Stokes solver `ufe` + solver-independent UQ library `uqkit`, on the DFG cylinder

Version 1.0 (2026-12-08). Self-contained build specification for a from-scratch implementation. It does not assume
access to any earlier code. It extends `SPEC_HIGH_LEVEL.md` (goal, ground rules, physical problem, acceptance
targets), which stays normative. This document fixes **architecture, data contract, mathematics and numerics,
known difficulties, the work breakdown for parallel agents, and detailed definitions of done**.

Numbers marked *(ref)* were **measured on a reference implementation built to this design** (Python 3.13,
numpy/scipy/SuperLU, single core of a 14-core laptop-class CPU). Use them as expected ballpark values and as
regression targets, not as hard requirements, unless a section says "must".

---

## 0. How to use this document

* **Single agent:** follow §11 in wave order; each work package (WP) lists inputs, outputs, owned files and its
  definition of done (DoD). Do not start a WP before its dependencies pass their DoD.
* **Orchestrator + workers:** the orchestrator owns the **data contract (§3)**, the root `pyproject.toml`/lock file,
  the integration adapter, and merges. Workers own disjoint directories (§11.1). Changes to §3 need orchestrator
  sign-off. Each worker reports in ≤ 15 lines: built / tests / known gaps / interface requests.
* **Labelling rule (all agents):** every number in a report is either *measured* (by a script in the repo, re-runnable)
  or *estimated* (stated as such). Reference values from memory must be checked at the source before entering a test.
* **Stop rules:** stop and ask when a requirement is ambiguous, when the contract looks wrong, or when a DoD cannot be
  met without changing scope. Do not loosen a test tolerance to make a test pass without writing down why.

## 1. Scope tiers (for experiments at different effort levels)

| Tier | Solver side | UQ side | Integration |
|---|---|---|---|
| **T1 (core)** | mesher, P1/P2 FE, Taylor–Hood, IPCS, steady Picard–Oseen, isoparametric cylinder, forces, DFG 2D-1/2D-2, verification ladder, config/run identity/status/restart | core contract, designs, weighted POD, GP, PCE, field surrogate, validation, Sobol/Morris | adapter (physics parameters only), steady 3-parameter study |
| **T2 (full)** | + Newton, forward sensitivities, linear stability and `Re_c`, template mesh + harmonic morphing (ellipse geometry), phase-invariant unsteady outputs | + HSIC, active subspaces, field Sobol, calibration (all engines, diagnostics) | + geometry parameters, joint steady/unsteady campaign with regime labelling, unsteady calibration with LOO coverage, non-inverse-crime truth |
| **T3 (stretch)** | performance items of §9.3 | + robust optimisation, multi-fidelity | + robust design study, multi-fidelity study, figures/viewer |

## 2. Repository and packaging architecture

### 2.1 Layout (must)

```
<repo>/
  pyproject.toml            # project "ufe" (src layout) + dev group; uqkit as an editable path dependency
  uv.lock                   # single lock file at the root (never a second one under uq/)
  src/ufe/                  # solver package
    __init__.py  __main__.py (CLI)
    config.py               # frozen dataclass configs, canonical JSON, config hash, schema version
    status.py               # Status IntEnum + SolverFailure exception (mirrors uqkit codes)
    linalg.py               # factorised sparse solver behind a small interface (SuperLU today)
    mesh/        core.py (Mesh, curves, tags, mesh_id)  distmesh.py  simple.py (structured meshes)  morph.py
    fem/         quadrature.py  elements.py (Lagrange P_k)  geometry.py (affine/isoparametric map)  space.py (Space, EvalOps, form)
    physics/     ns.py (TaylorHoodOperators)
    solvers/     ipcs.py  steady.py (Picard + Newton)  continuation.py  sensitivity.py  stability.py
    qoi.py                  # forces, probes, St, unsteady statistics, phase-cycle fit, FieldGrid
    cases/       spec.py (CaseSpec, TagSpec, ParamSpec, registry)  cylinder_channel.py  dfg_reference.py
    runner.py               # run(config) -> RunResult; results dir keyed by hash; restart
    verification.py         # verification ladder (python -m ufe.verification regenerates the report)
    uq.py                   # THE ONLY module importing uqkit: CylinderModel adapter
  tests/                    # ufe tests (fast by default; @pytest.mark.slow for DFG/convergence)
  uq/
    pyproject.toml          # project "uqkit": deps numpy, scipy; extras test (pytest, scikit-learn), plot (matplotlib)
    uqkit/       core/ design/ reduce/ surrogate/ validation/ sensitivity/ calibrate/ robust/ multifid/ exec/ testing/
    tests/
    docs/DECISIONS.md       # numbered decisions (D1, D2, ...) for every contract-relevant choice
  benchmarks/               # long studies (DFG, campaigns, UQ studies); never collected by pytest
  docs/                     # DESIGN.md, VERIFICATION.md, study reports, BUILD_LOG.md
```

### 2.2 Rules

* `uqkit` imports only numpy/scipy (+ matplotlib lazily in reporting). A test asserts that `import ufe` does not import
  `uqkit` (run in a subprocess).
* Run `pytest` **from the repo root** for both suites (`pytest` → `tests/`, `pytest uq/tests`).
* Ruff rules `E F W I B UP`; line length 120 (`ufe`), 100 (`uqkit`).
* Type hints and docstrings stating the equations implemented and literature references.
* Seeds everywhere (`numpy.random.default_rng`); no global RNG state.
* Parallel workers: `multiprocessing` with **`spawn`**, BLAS/OpenMP threads pinned to 1 in workers
  (`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1` set before numpy is imported in the child). Test
  `conftest.py` pins threads too.

## 3. Data contract (freeze early: it is cheap to freeze and expensive to change)

### 3.1 Status codes (identical integer values in both packages; contract test)

`OK = 0, CFL_BLOWUP = 1, MESH_FAIL = 2, NO_CONVERGENCE = 3, TIMEOUT = 4, OTHER = 9`. The enum is frozen. New failure
kinds map onto these codes with a message.

### 3.2 Run identity

`canonical_json(obj)`: `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True)` after
converting dataclasses, tuples, numpy scalars and arrays to plain JSON. Floats use `repr`, and non-finite values are
rejected. `config_hash = sha256(canonical_json).hexdigest()`. Both packages implement the same function, and a contract test asserts equal hashes
on the same plain data. Every config carries `schema_version` (e.g. `"ufe.run/1"`). Adding a config field bumps
the version. Older versions stay readable (missing fields get defaults). Every hash changes once at a bump, which is
acceptable early and costly late.

### 3.3 Parameters (`uqkit.core`)

```python
class Role(Enum): UNCERTAIN; DESIGN; CALIBRATE; NUISANCE
@dataclass(frozen=True)
class Param:
    name: str; dist: Distribution; role: Role = Role.UNCERTAIN
    group: str | None = None; unit: str = ""; nominal: float | None = None
class ParamSpace:
    params; names; d
    select(role) -> ParamSpace            # sub-space
    embed(theta_sub, sub_space, fixed=None) -> theta_full   # fill others from fixed[name], else nominal, else raise
    from_unit(U) -> Theta ; to_unit(Theta) -> U             # inverse CDF / CDF, per marginal
    logpdf(Theta); sample(n, rng); nominal_vector()
```

* Distributions: `Uniform, Normal, TruncNormal, LogNormal, Beta, Discrete(levels, probs)`, each with `cdf, ppf,
  logpdf, sample, to_config`.
* **Canonical coordinates = unit cube for every parameter.** Gaussian-specific methods apply `Φ⁻¹` themselves.
  Clip `u` to `[1e-16, 1 − 1e-16]` for unbounded marginals.
* Discrete: `from_unit` = interval lookup, `to_unit` = interval midpoint (round trip exact on values, not on `u`).
* Random input fields via KL: `FieldInputSpec(mean, basis, eigenvalues)`, `field = mean + basis @ (√λ ⊙ ξ)`, with the
  group's `ξ` parameters ~ N(0, 1).

### 3.4 Fields: the one important modelling choice

```python
@dataclass(frozen=True)
class FieldSpec:
    name: str; n_nodes: int; weights: "sparse SPD (n,n) | ndarray (n,)"; mesh_id: str
    n_comp: int = 1; coords: ndarray | None = None; t: ndarray | None = None; layout: str = "template_dof"
    def inner(a, b) -> float      # sum over components of a_cᵀ W b_c
```

* A field sample is `(n_nodes, n_comp)` or `(nt, n_nodes, n_comp)`, **always with the component axis**.
* **Fields live as dof vectors on a fixed template mesh** (reference coordinates). For geometry-varying cases the mesh
  is deformed with a fixed topology, so every sample has the same length and the same node meaning. `weights` = the
  template-mesh **consistent P1 mass matrix** (or lumped weights). Using reference-mesh weights for deformed samples is
  a documented approximation.
* The UQ side may assume: fixed `n_nodes`, SPD weights, a fixed time axis. It may **not** assume: element type, connectivity,
  dimension, a uniform grid, or diagonal weights. It never interpolates between meshes; a dataset refuses mixed `mesh_id`s.
* Observation operators (sensors) are sparse matrices `H (n_obs × n_nodes)` supplied by the solver side.

### 3.5 Results, datasets, models

```python
@dataclass
class Result:
    scalars: dict[str, float]; fields: dict[str, ndarray]; status: Status = OK; cost: float = nan; meta: dict = {}
class Dataset:     # append-only, crash-safe, resumable, memory-mappable
    space; scalar_names; field_specs; theta (n,d); U (n,d); scalars (n,m); fields[name] (n,...); status; cost; fidelity
    meta (dataset-level dict); row_meta (list of per-row dicts)
    append(thetas, results); valid() -> mask; subset(idx); split(train_frac, rng, stratify=None); save(path); load(path, mmap=True)
class Model(Protocol):
    space; scalar_names; field_specs; fidelity: int; cost_estimate: float
    def evaluate(self, theta) -> Result
    # optional: evaluate_batch(Theta); gradient(theta) -> {output: (*shape, d)}; config() -> dict (for study identity)
```

* Failure semantics: non-OK rows store NaN outputs plus their status. A result claiming `OK` with missing or non-finite
  outputs is stored as `OTHER` with a message. Wrong field shapes raise (programming error). Exceptions inside a study
  become `OTHER` rows `"<ExcType>: <msg>"`.
* Storage v1: a directory of `.npy` segments plus `manifest.json`. Each append writes a new immutable segment (atomic
  rename, then atomic manifest replace), so appends survive a kill. Studies compact at the end. Sparse weights go in `.npz`.
* `Study(model, design, store, seed, space=None, fixed=None).run(executor, n)`: stores the unit-cube plan, resumes by
  row count, and raises `ConfigMismatchError` if the model, design, seed or fixed values hash differently. Growing `n`
  calls `design.generate(space, n_new, rng, existing=plan)`.
* Executors: `SerialExecutor`, `LocalPoolExecutor(workers, blas_threads=1)` (`spawn`). Interface: `map(fn, items)`.
* Models must be picklable (or built from a picklable factory) and deterministic in θ.

## 4. The problem family (solver side)

### 4.1 DFG definitions (normative; see the high-level spec §3 for the intervals)

* Domain `[0, 2.2] × [0, 0.41]`; cylinder centre `(0.2, 0.2)`, `R = 0.05`; `ν = 1e-3`; ρ = 1.
* Inflow `u(0, y) = Ū · 6 y (H − y)/H² · (1 + tilt (2y/H − 1))`. `tilt` is an extra UQ parameter that keeps the flow
  rate fixed; DFG uses `tilt = 0`. Apply a cosine start-up ramp over `t ∈ [0, 0.5]` for unsteady runs.
* Tags: `inflow` (x = 0), `outflow` (x = L), `wall` (y = 0, H), `cylinder` (curved).
* 2D-2 output definitions: over a converged period, `C_D,max`, `C_L,max`, `St = D f / Ū` with `f` from lift
  zero-crossings, and `Δp(t₀ + 1/(2f))` with `t₀` the time of `C_L,max`. Integration window: t ∈ [5, 8] after a run to
  T = 8 *(ref)*.

### 4.2 Parametric family `cylinder_channel`

| Parameter | Section | DFG value | Admissible box *(ref)* | Notes |
|---|---|---|---|---|
| `Ubar` | physics | 0.2 (2D-1) / 1.0 (2D-2) | 0.05–1.5 | mean inflow |
| `nu` | physics | 1e-3 | 0.5e-3–2e-3 | |
| `tilt` | physics | 0 | ±0.3 | inflow asymmetry |
| `R` | geometry | 0.05 | 0.03–0.08 | area-equivalent radius, `D = 2R` is the reference length |
| `cx`, `cy` | geometry | 0.2, 0.2 | 0.14–0.30, 0.12–0.29 | |
| `aspect` | geometry | 1 | 0.65–1.5 | ellipse `r_x = R√aspect`, `r_y = R/√aspect` (area preserved) |
| `angle` | geometry | 0 | ±0.4 rad | counter-clockwise rotation |
| `H`, `L` | geometry | 0.41, 2.2 | 0.34–0.50, 1.6–2.8 | |

`Re = Ubar · 2R / ν`. Coefficients use `D = 2R`. For an ellipse, the pressure probes sit at the front and rear apexes
`c ∓ Q(angle)(r_x, 0)`. `L_a` is measured along `y = cy` from the exact obstacle intersection.

### 4.3 Case specification (declarative)

`CaseSpec(name, tags: {name: TagSpec(kind, curved)}, params: {name: ParamSpec(section, default, bounds,
analytic_sensitivity)}, default_geometry, levels)`. Case families register as plugins (`register_family(module)`).
`validate_geometry` rejects unknown keys (typos must not pass silently). `validate_mesh` checks the tags. The runner only
talks to a family through `setup(config) -> CaseSetup` (mesh, spaces, operators, BC providers, probes, QoI hooks).

## 5. Solver mathematics and numerics

### 5.1 Mesh generation (owned; DistMesh-style, Persson & Strang 2004)

* Signed distance `d(p) = max(d_rect(p), −d_obstacle(p))`. Size function
  `h(p) = min(h_cyl + grow·d_cyl, h_wake + wake_grow·dist_to_wake_segment, h_max)`. The wake segment runs from the
  obstacle centre over `wake_len = 1.7` downstream.
* Algorithm: hexagonal lattice at spacing `h₀`, kept with probability ∝ `1/h²`. Fixed points: the 4 corners **and the
  pressure-probe points** (so Δp is a vertex evaluation, with no point location on a curved boundary). Loop:
  Delaunay (`scipy.spatial.Delaunay`) whenever points have moved > 0.1 h₀; drop triangles whose centroid lies outside;
  bar forces `F = max(L₀ − L, 0)` with `L₀ = 1.2 h_bar · scale`; `p += 0.2 F`; project escaped points back along
  `∇d`; stop when the maximum interior move < 2e-3 h₀ (≤ 600 iterations). Then snap near-boundary points exactly onto
  the walls and the circle, re-triangulate, orient counter-clockwise, and check the minimum angle (≥ 10°, else
  `MESH_FAIL`).
* Levels *(ref)*:

| Level | `h_cyl, grow, h_wake, wake_grow, h_max` | cells | vertices | NS unknowns | use |
|---|---|---|---|---|---|
| level0 | 0.004, 0.25, 0.014, 0.22, 0.045 | ≈ 2.9k | 1,568 | 13.7k | UQ campaigns |
| level1 | 0.003, 0.20, 0.010, 0.18, 0.040 | ≈ 4.8k | 2,521 | 22.2k | verification / higher fidelity |
| level2 | 0.002, 0.15, 0.007, 0.15, 0.030 | ≈ 9.0k | — | 41.2k | DFG verification |

* The mesh depends on qhull and on the seed. Seed it, **save the mesh with each run**, and identify it by
  `mesh_id = sha256(points, cells, tags, curves)[:16]`.
* `Mesh`: points `(nv, 2)`, cells `(nt, 3)` CCW, boundary facets `(nf, 2)` with string tags, `curves: {tag: Circle |
  Ellipse}` (exact descriptors with `project(x)` and `distance(x)`), `mesh_id`, `template_id`.

### 5.2 Finite elements

* Lagrange `P1`, `P2` on the reference triangle (barycentric formulas; general `P_k` optional). The element order is
  a parameter `k`; only k ∈ {1, 2} is required.
* Dof numbering for P2: vertices first, then one dof per **global edge** (stable edge numbering; it is reused for
  morphed meshes).
* Quadrature: 7-point degree-5 rule (Radon) for assembly. Collapsed Gauss–Jacobi of any degree for error norms (degree 8).
* **Geometry map:** affine (order 1) or **isoparametric P2** (order 2). The midpoints of edges on curved tags are
  projected onto the exact curve. Jacobians are evaluated per cell and quadrature point; only cells touching a curved
  edge differ from affine. For an `Ellipse`, use the closed-form parametric projection
  `φ = atan2(ỹ/r_y, x̃/r_x)`: it maps chord midpoints to exact parametric arc midpoints, smoothly in the parameters.
* **Vectorised assembly (no per-element Python loops):** for a space and a quadrature rule, build sparse
  evaluation operators `Q_val, Q_dx, Q_dy` of shape `(n_cells·n_q, n_dofs)` (basis values and physical gradients at
  every quadrature point) and the weight vector `w = |det J| · ω`. Then every bilinear form is
  `form(Qa, Qb, w, coeff) = Qaᵀ diag(w·coeff) Qb`. Coefficients are arrays at the quadrature points, so variable
  coefficients (fields) come for free. This one primitive covers mass, stiffness, divergence, convection, Jacobian
  blocks and the morphing operator.

### 5.3 Taylor–Hood operator set

`V = (P2)²` velocity, `Q = P1` pressure (inf–sup stable; P1/P1 must show β_h = 0 in the inf–sup test).
Assemble once per mesh: `M2` (P2 mass), `K2` (P2 stiffness), `Dx, Dy` (`∫ q ∂_x φ`, P1 × P2), `Kp` (P1 stiffness for
the pressure Poisson step), `M1` (**consistent** P1 mass, symmetrised; it is the field inner product), `m1` (lumped P1
mass = row sums of M1), HRZ-lumped P2 mass (positive weights). Convection `N(u)_c = ∫ (u·∇u_c) φ`: a sparse path (via
`Q` operators) and a **fused numba element kernel** (same result to round-off; together with row-restricted force evaluation it took a
level-0 2D-2 run from 77 s to 51 s *(ref)*).
Vertex vorticity = lumped L² projection: `ω = (Dx v − Dy u) / m1`.

### 5.4 Unsteady solver: IPCS (incremental pressure correction)

```
1) M (u* − uⁿ)/dt + N_AB2 + ν/2 K (u* + uⁿ) = Dᵀ pⁿ        u* = g(t^{n+1}) on Dirichlet dofs   [CN diffusion, AB2 convection]
2) Kp φ = −(1/dt) D u*                                       φ = 0 on the outflow (or one pinned dof for enclosed flows)
3) M (u^{n+1} − u*) = −dt G φ ,   p^{n+1} = pⁿ + φ
```

* `N_AB2 = 3/2 N(uⁿ) − 1/2 N(uⁿ⁻¹)`, with a first-order start on step 1. All three matrices are constant: **factorise
  once** (SuperLU, COLAMD ordering) and back-solve each step. The cost per step is dominated by the 3 back-solves (≈ 42 %)
  and the convection term (≈ 29 %) *(ref)*.
* Dirichlet data per tag, as constants or callables `g(x, t)`. Later tags win on shared dofs (corners).
* Expected orders: velocity 2 in time, pressure **1** (the non-rotational scheme; the rotational form is an optional
  upgrade).
* **Explicit convection ⇒ CFL limit.** At level 0 with `Ubar = 1`, `dt = 1e-3` blows up and `dt = 5e-4` is stable
  *(ref)*. Policy: `dt = 5e-4 · min(1, 1/Ubar)` at level 0, smaller on finer levels (3.5e-4 at level 1, 2.5e-4 at level 2).
  Blow-up detection every 20 steps: any non-finite value, or `max|u| > 20 × peak inflow` ⇒ `SolverFailure(CFL_BLOWUP)`
  with time and step.
* Restart state `(uⁿ, uⁿ⁻¹, pⁿ, Nⁿ⁻¹, t, step)` plus a dynamics key (hash of everything except `T` and the outputs).
  N steps + save + load + N steps must be **bit-identical** to 2N steps. Loading a state from another mesh or dynamics
  must be refused.

### 5.5 Forces (must: variational / residual method)

Do **not** integrate the stress over the curved boundary. Compute the force as the momentum residual on the obstacle
dofs: `F_c = −Σ_{i ∈ cyl dofs} R_i^{mom,c}(u, p)`, where `R` is the discrete momentum equation without the Dirichlet
constraint (time-derivative, viscous, convective and pressure terms, in the same discretisation as the solver). Keep
row-restricted copies of `M2, K2, Dᵀ` for the obstacle rows. This is super-convergent and cheap.
`C = 2F/(Ubar² D)`.

### 5.6 Steady solvers

* Unknowns `x = (u_x, u_y, p)`; Dirichlet elimination; do-nothing outflow.
* **Picard–Oseen**: solve `[νK + C(w)] u − Dᵀp = f, −Du = 0` with `w` the previous iterate. Globally robust at moderate
  Re, about 22–27 iterations *(ref)*.
* **Newton (T2)**: residual `R(x)` as above. Jacobian = Oseen blocks plus the reaction blocks
  `C'_cd(w)_ij = ∫ φ_j ∂_d w_c φ_i`, assembled with the same `form` primitive. Check `J` against a central FD of `R`
  (≤ 1e-8 relative). Stopping rule: `‖R_F‖ ≤ 1e-10 ‖R_F(x₀)‖ + 1e-13`. Expect 4–5 iterations from the Stokes start at
  Re 20 with order ≈ 2 *(ref)*.
* Globalisation stages, applied in order and reported: (1) start from the Stokes solution or a supplied warm start;
  (2) backtracking line search on ‖R‖ (Armijo 1e-4, α down to 1/64); (3) optional Picard warm-up steps; (4)
  natural-parameter **continuation in Re** (via ν) from min(Re, 20) in geometric steps, halving a failed step at most
  8 times. Then `NO_CONVERGENCE`. A singular factorisation counts as a stage failure.
* The steady branch exists above the shedding onset (it is unstable there): return `OK` plus `stable = False` when
  stability is requested. Do not mask it inside the solver.
* Cost *(ref)*: level-0 Newton solve 0.8 s, Picard 3.4 s. **Setup (mesh + spaces + operators) 2.3 s dominates.**
  Cache it per process (warm workers): steady sample 5.2 s cold → 1.3–1.6 s warm.

### 5.7 Forward sensitivities (T2)

At the converged state: `J_FF ẋ_F = −(∂R_F/∂θ + J_FB ġ_B)`, with `ẋ_B = ∂g/∂θ`. ν enters through `∂R/∂ν = [K u; 0]`;
`Ubar` and `tilt` through `g` (analytic `∂g/∂θ`). This costs one back-solve per parameter with the already factorised
Jacobian. QoI derivatives: forces from the full Jacobian rows of the obstacle dofs, Δp from the probe matrix,
`L̇_a = −u̇_x(x_r)/∂_x u_x(x_r)`. Verify against central FD of full solves. Geometry derivatives are not required
(use FD through the morphing).

### 5.8 Linear stability and the critical Reynolds number (T2)

* Generalised eigenproblem `−J_FF v = λ M_FF v`, with `M = blockdiag(M2, M2, 0)` (the singular pressure block yields
  infinite eigenvalues, which shift-invert maps to 0). Use ARPACK shift-invert on `(−J − σM)⁻¹M` with a complex SuperLU
  factorisation and shifts `σ ∈ {0, iω_g, 2iω_g}`, `ω_g = 2π·0.27·Ubar/D`. Keep the `n_eig` eigenvalues with the
  largest real part. Check the relative residual ≤ 1e-8.
* `critical_reynolds`: continue the steady branch in ν and run a secant/bisection on `Re ↦ Re λ₁(Re)` until
  |ΔRe| < 0.01.
* Expected *(ref)*: **Re_c = 48.68 / 48.76 / 48.92** on levels 0/1/2 (Ubar-based; × 1.5 for U_max-based), `St_c ≈
  0.267`. This is **not** the unconfined value 46–47. Geometry moves it a lot: aspect 0.8 → 40.0, 1.0 → 48.7,
  1.3 → 64.9 *(ref)*.
* Exact test: scale invariance `λ(Ubar, ν) = (Ubar/Ubar′) λ(Ubar′, ν′)` at fixed Re. Cross-check: the IPCS growth rate
  from a small perturbation at Re 55 matches Re λ₁ to ~4e-4 *(ref)*.
* Pin BLAS threads: concurrent unpinned eigen-solves were 10× slower *(ref)*.

### 5.9 Geometry variation: fixed-topology template + stiffened harmonic morphing (T2)

* Mesh the **template** once at the default geometry. A sample geometry deforms it:
  `X = X₀ + d`, with `d ∈ (P1)²` solving `−∇·(κ ∇d) = 0` on the template domain and Dirichlet data `d = δ(θ)` on the
  boundary. On the obstacle, `δ` maps each template point `c₀ + R₀(cos φ, sin φ)` to `c + Q(α)(r_x cos φ, r_y sin φ)`.
  On the outer boundary, `δ` is the affine scaling by `(L/L₀, H/H₀)`.
* **Stiffening law (must; others fail)**: `κ(x₀) = 1 + ℓ₀ / max(d_obs(x₀), d_min)`, where `d_obs` is the exact
  distance to the obstacle facets, `ℓ₀` the obstacle half-extent and `d_min` half the mean obstacle facet length.
  Measured alternatives *(ref)*: uniform Laplace folds cells at R = 0.10 and at cy = 0.12; inverse-cell-area stiffening
  survives R = 0.10 but folds the coarse cell row near a wall at cy = 0.12. Distance stiffening survives R ∈ [0.025, 0.10],
  cy ∈ [0.10, 0.31], aspect 0.65–1.5, angle ±0.4, H 0.35–0.50 with min angle ≥ 15° *(ref)*.
* One factorisation of the scalar `K_κ,FF` per worker (17 ms), then 2 back-solves per sample (0.3 ms) *(ref)*.
  After morphing, re-project the curved-edge P2 nodes onto the new exact curve.
* At the default geometry, return the **exact template instance** (bit-identical `mesh_id`). Morphed meshes keep
  `template_id`; `mesh_id` hashes the physical mesh, but fields carry the template `mesh_id`.
* Guards ⇒ `MeshError` ⇒ `MESH_FAIL`: an analytic pre-check of obstacle clearance to all four boundaries (rotated
  ellipse half-extents); inverted cells; minimum angle < 10°; `min det J / det J₀ < 0.05`, evaluated at quadrature points
  **and at all 6 P2 nodes of curved cells** (curved edges can fold near corners).
* Tests: zero displacement ⇒ d ≡ 0; rigid translation reproduced to ≤ 1e-13 for any κ; affine maps reproduced for
  constant κ; morphed vs freshly meshed circle at R = 0.04, 0.06: `C_D` within 0.02 %, `L_a` within 0.1 % *(ref)*.

### 5.10 QoIs and phase-invariant outputs (T1 for scalars, T2 for fields)

* **Steady**: `cd, cl, dp, La` (plus derivatives, eigenvalues and `stable` when requested). `L_a`: root of `u_x` along
  the wake line found **on the P2 function** (secant steps), not by linear interpolation of vertex values. Linear
  interpolation gave a mesh-noise floor of ~1e-3 that ruined interval coverage *(ref)*.
* **Lift crossings (two passes)**: (1) upward zero-crossings of `C_L − mean(C_L)` by linear interpolation; (2) recompute
  the mean by trapezoidal integration over the complete cycles `[t₀, t_M]`, then recompute the crossings. This removes
  the fractional-period bias that otherwise produces a sawtooth along parameter sweeps.
* **Scalars over complete periods only**: `period`, `period_std`, `n_periods`, `St = D/(Ubar·period)`; for `cd, cl,
  dp`: `mean, rms` (fluctuation), `max, min` (parabolic peak refinement), `amp`; `dp_half`; `cl_growth` = lift
  amplitude in the last quarter / first quarter of the window (≈ 1 when saturated; a stationarity diagnostic).
* **Phase-locked fields**: map each snapshot time in `[t₀, t_M]` to a phase `φ ∈ [0, 1)` within its period and fit `H`
  real Fourier harmonics by least squares. This gives the mean field `c₀`, complex harmonics `Ŝ_h = a_h − i b_h`, a
  `K`-phase cycle at `φ_k = k/K`, and RMS from trapezoidal time weights. Phase 0 is the **upward lift zero-crossing**.
  Defaults *(ref)*: `K = 16`, `H = 4`, a snapshot every 10 steps. When no cycle is requested, accumulate mean/RMS online
  (O(n_v) memory).
* `require_shedding`: fewer than 3 crossings or `cl_amp < 0.02` ⇒ `NO_CONVERGENCE`.
* Field outputs live on **P1 vertices** (velocity: vertex values of the P2 field), with `FieldGrid(n_nodes, coords,
  weights=M1, mesh_id, space="p1", mass="consistent")`. Unsteady outputs: `vel_mean, vel_rms, p_mean, p_rms,
  omega_mean, omega_rms, vel_cycle (K,nv,2), omega_cycle (K,nv,1)`, and optional harmonics and instantaneous fields.
  Steady outputs: `vel, p, omega`.
* Storage budget: about 3 MB per unsteady run with cycle fields and a coarse transient record *(ref)*. Store full
  space–time only for a flagged subset.

### 5.11 Configuration, runner, CLI

* `RunConfig = (case, mesh: MeshConfig(level, geometry, morph, min_angle, min_det_ratio, seed), physics: PhysicsConfig
  (nu, Ubar, tilt, ramp), numerics: NumericsConfig(solver="ipcs"|"steady", dt, T, steady_method, tol, maxit,
  continuation, blowup_factor, check_every, convect="numba"|"sparse"), outputs: OutputConfig(history_every,
  snapshot_times, t_avg, avg_every, cycle_phases, cycle_harmonics, require_shedding, sensitivities, stability,
  save_fields, save_state), schema_version)`. All frozen dataclasses with `replace(**sections)`.
* `run(cfg, out_dir=None, restart=None) -> RunResult(status, message, summary, history, fields, wall, config_hash,
  mesh_id, template_id)`. Results go to `<out_dir>/<hash[:16]>/` (`config.json, result.json, history.npz, fields.npz,
  state.npz, mesh.npz`) and are **reused** if present. Any exception becomes a status, never a crash of the caller.
* Presets `dfg-2d1` (steady), `dfg-2d1-ipcs`, `dfg-2d2`. CLI: `python -m ufe preset dfg-2d2 --level level1 --T 8 --dt
  3.5e-4`, `python -m ufe run cfg.json --out runs/`, `python -m ufe critical-re --level level1`.

### 5.12 Verification ladder (must; `python -m ufe.verification` regenerates the report)

| Test | Expected order (slope over the last refinements) | *(ref)* measured |
|---|---|---|
| Poisson MMS, square, P1 / P2 | L² 2 / 3, H¹ 1 / 2 | 2.04/1.02, 3.04/2.03 |
| Poisson on an annulus, P2: straight chords vs isoparametric | ≈ 2 (geometry-limited) vs 3 | 2.05/1.59 vs 3.03/2.02 |
| Stokes MMS, Taylor–Hood | u L² 3, u H¹ 2, p L² 2 | 2.99/2.01/2.3 |
| inf–sup constant β_h | Taylor–Hood bounded and roughly constant; P1/P1 → 0 | 0.44 constant; 0 |
| Kovasznay flow, Re = 40 (Picard and Newton) | 3 / 2 / 2 | 3.03/2.03/2.06 |
| Taylor–Green vortex, IPCS, dt halving (self-convergence) | velocity 2, pressure 1 | 2.00, 1.01 |
| DFG 2D-1/2D-2, three levels, straight vs isoparametric | intervals: all on level 2 | see §5.13 |

### 5.13 Expected DFG results *(ref, isoparametric)*

| Level | 2D-1 `C_D` | `C_L` | `Δp` | `L_a` | 2D-2 `St` | `C_D,max` | `C_L,max` | `Δp_half` | 2D-2 wall time |
|---|---|---|---|---|---|---|---|---|---|
| level0 | 5.5781 | 0.01038 ✗ | 0.11739 | 0.08465 | 0.2988 | 3.2317 | 1.0299 ✗ | 2.4866 | ≈ 110 s |
| level1 | 5.5790 | 0.010534 | 0.11786 ✗ | 0.08464 | 0.30037 | 3.2281 | 1.0051 | 2.4918 | ≈ 235 s |
| level2 | 5.5793 | 0.010625 | 0.11747 | 0.08459 | 0.30144 | 3.2271 | 0.99013 | 2.4838 | ≈ 480 s |

Lessons: the ~2 % lift error at level 0 is **spatial resolution**, not the polygonal cylinder and not dt (dt changes
`C_L,max` by < 1e-4; the curved boundary by ≤ 0.002). Point-pressure Δp carries a mesh noise of a few 1e-3 on levels
0–1. The isoparametric boundary matters most for `C_D`. The level-2 `C_L,max` decreases toward ≈ 0.986 under further
refinement (just below the 1996 interval), so a slow test may accept [0.985, 1.01] **with a written justification**.

## 6. UQ library: components and algorithm choices

Every method has (a) a known-answer test, (b) a convergence or behaviour test, and (c) a failure-mode test. Statistical
tests use fixed seeds and stated tolerances. The whole suite runs in < 5 min.

### 6.1 Designs (`uqkit.design`)

MC, LHS (+ maximin optimisation), scrambled Sobol/Halton (via `scipy.stats.qmc`; continue the same sequence when seeded
and given the same-seed prefix), full factorial, Morris trajectories (n a multiple of d+1), Saltelli matrices `A, B,
AB_i[, BA_i]` (N rows per block), `MaximinAugment`, acquisition-driven augmentation with local penalisation. Quality
metrics: discrepancy, maximin distance, projections. `generate` returns **new** points only.

### 6.2 Field reduction (`uqkit.reduce`)

* **W-weighted PCA/POD** via the snapshot method. With `W = LLᵀ` (sparse Cholesky, or a diagonal square root for lumped
  weights), the modes are W-orthonormal. Truncate by rank, energy (relative to the centred energy) or tolerance (relative
  to the raw W-norm). Report the reconstruction error versus rank.
* Known answers: equals the Eckart–Young optimum in the W-norm (compare with an SVD of `Lᵀ X` computed independently);
  correct on **non-uniform node weights**.
* Space–time POD (stacked or separable); KL of input random fields from a covariance kernel.

### 6.3 Surrogates (`uqkit.surrogate`, `uqkit.validation`)

* Inputs are always unit-cube coordinates.
* **Gaussian process (own)**: ARD squared-exponential and Matérn 5/2; constant mean; marginal-likelihood fit with
  L-BFGS-B on log-hyperparameters and multi-start; Cholesky with jitter. Required hardening (each item fixed a measured
  failure *(ref)*):
  1. Centre and **standardise the outputs** inside `fit`, and report hyperparameters in original units.
  2. **Relative nugget** `1e-8 · σ_f²` inside the covariance; floor the predictive variance at that value (never 0 or
     negative), with a warning when the raw variance was significantly negative.
  3. Length-scale bounds in the unit cube **[0.02, 10]** (not 100), `σ_f² ∈ [1e-3, 1e3]`, `σ_n² ∈ [1e-9, 1]`
     (standardised units).
  4. Weak log-priors on the hyperparameters (`log ℓ ~ N(log 0.5, 2²)`, `log σ_f² ~ N(0, 2.5²)`) in the optimised
     objective only.
  5. Closed-form LOO residuals and variances (exact at fixed hyperparameters); multi-output with a shared kernel or
     independent kernels; analytic input gradients; **full predictive covariance and posterior sample paths** (needed
     for risk measures).
  Residual behaviour to expect: over-confident when under-resolved, conservative on very smooth data.
* **PCE (own)**: orthonormal Legendre (uniform) / Hermite (normal) bases; total-degree and hyperbolic truncation;
  least squares and sparse selection (LAR or OMP with a CV-chosen size); analytic mean, variance and Sobol indices.
  **Pitfall** *(ref)*: a degree-4 PCE in 6-D on 128 samples overfitted and reported a Sobol index of 0.44 for a
  parameter whose true index is ≈ 0.001. Always cross-validate the degree, and prefer GP + Saltelli when data is scarce.
* **FieldSurrogate** = reducer + regressor on the coefficients. Error budget: truncation + regression = total
  (Pythagoras for W-orthonormal modes). **The predictive std must include the training truncation variance**
  `mean((X − decode(encode(X)))², axis=0)`. Without it, sensor-based 90 % coverage was 0.64; with it 0.83 *(ref)*.
* Baselines: kernel ridge/RBF; sklearn only as an oracle.
* Validation: k-fold, hold-out, LOO; RMSE, NRMSE, **Q²**, W-weighted field error maps, predictive-interval coverage,
  calibration curves, standardised residuals `z`.

### 6.4 Sensitivity (`uqkit.sensitivity`)

All methods act on a callable on the unit cube (Model via `from_unit`, Surrogate, FieldSurrogate, or plain function).
Failed rows are dropped tuple-wise and counted.
* Sobol: Saltelli-2010 first order + Jansen total order; optional second order; **bootstrap CIs resample whole row
  tuples**; convergence with N. PCE-analytic Sobol. Morris (μ*, σ, unit-cube effects). HSIC with a permutation test
  (O(n²)). Active subspaces from gradients or FD. **Field Sobol**: per-node maps plus an aggregated index (W-weighted ratio
  of partial to total variance).
* Known answers: Ishigami (analytic S1/ST), Sobol g-function, a linear model. Physics known answers on solver data:
  dimensionless outputs depend on Ubar and ν only through `ln Re` (e.g. ST of St ≈ 0.865 / 0.135 / 0 for Ubar / ν /
  tilt when Ubar ∈ [0.75, 1.25], ν ∈ [0.9, 1.1]e-3 *(ref)*); `Re_c` has ST(ν) ≈ 0.

### 6.5 Calibration (`uqkit.calibrate`)

* Work in `z = Φ⁻¹(u)`, `u = to_unit(θ)`, so the prior is exactly N(0, I) (no Jacobian term). Posterior samples are
  returned in physical θ of the CALIBRATE sub-space.
* `ForwardMap` = model or surrogate ∘ observation operator. `NoiseModel` = iid, diagonal or correlated; noise is
  optionally estimated (`σ = σ₀ e^φ`, lognormal prior). **The likelihood variance = noise + surrogate predictive variance**
  (diagonal approximation is acceptable). Without this inflation, 90 % coverage fell to 0.12–0.59; with it, 0.78–0.95
  *(ref)*.
* Engines (own): MAP (scipy optimiser, multi-start), Laplace (Gauss–Newton covariance; do not evaluate the log-posterior
  on all draws by default), adaptive Metropolis (Haario), affine-invariant ensemble sampler, HMC (when gradients exist),
  tempered SMC (adaptive tempering, resampling, MH moves; gives the evidence), ensemble Kalman inversion / ES-MDA.
  **MCMC engines start from a ball around the MAP by default.**
* Diagnostics: split R̂, ESS (per chain and for ensembles), autocorrelation, Kish ESS for weighted samples,
  posterior-predictive checks, simulation-based calibration. Report R̂/ESS as n/a where they do not apply
  (Laplace, SMC); do not default them to 1.
* Inverse-crime guard: synthetic truths come from a **different fidelity** (finer mesh level) than the training data.
* Coverage claims require **repeated held-out truths** (e.g. LOO over all runs, with binomial bands), never a single
  held-out run.
* Known answers: conjugate linear-Gaussian posterior (closed form) recovered by every engine; banana and bimodal
  targets for the samplers; SBC rank histograms flat.

### 6.6 Robust optimisation (`uqkit.robust`, T3)

* Risk measures on **losses** with weights and weight gradients: Mean, Mean + κσ, Quantile (VaR), **CVaR** (exact
  discrete Rockafellar–Uryasev with the fractional VaR atom; optional smoothing), exceedance probability. `sense="max"`
  and `">="` constraints are handled by negation. Chance constraints in quantile form.
* `RobustProblem(design space, uncertain space, objective, constraints, risk)`. Design variables are optimised in the
  unit cube. **Common-random-number SAA** with a fixed QMC sample, solved with `scipy.optimize` (SLSQP/L-BFGS-B when
  smooth, COBYLA/Nelder–Mead otherwise; multi-start). Failure policy: penalise (default), drop, or raise.
* **Surrogate SAA**: GP per output in the joint (design, uncertain) cube, iterate solve → risk band from **joint GP
  posterior paths** (CVaR intervals need the joint covariance) → risk-aware infill. **Warp unbounded uncertain inputs**
  (`w = Φ⁻¹(u)/8 + 1/2`) or the GP sees all tail mass at the cube edges.
* **Constrained Bayesian optimisation**: log-EI × P(feasible); "crn" (fixed sample: exact SAA) versus "fresh" sampling
  (noisy: targets the true risk).
* Cost reality *(ref)*: direct SAA on unsteady solver runs ≈ 190 CPU-h (infeasible); surrogate SAA seeded by an existing
  campaign needed 32 new runs.
* Known answers: newsvendor/closed-form CVaR, linear CVaR problems, Branin/Rosenbrock for BO.

### 6.7 Multi-fidelity (`uqkit.multifid`, T3; not yet exercised in the reference build)

* `MultiFidelityModel(levels: list[Model], costs)`. Fidelities: mesh levels 0/1/2 (cost ratio ≈ 1 : 2 : 4.5 *(ref)*).
  Optionally linear stability (λ₁) as a cheap regime classifier.
* Estimators: MFMC (Peherstorfer–Willcox–Gunzburger optimal allocation from the inter-level correlations), MLMC.
  Surrogates: recursive AR(1) co-kriging (Kennedy–O'Hagan / Le Gratiet) on top of the own GP, with discrepancy models.
* Known answers: variance reduction on analytic fidelity hierarchies matches the theoretical value; co-kriging beats
  single-fidelity at equal cost on a known pair. Expected physics: level-0 vs level-1 differences ≈ 0.03–0.15 % on `C_D`
  and Δp, ≈ 0.9 % on St, ≈ 2 % on lift.

## 7. Integration: adapter and studies

### 7.1 Adapter `ufe.uq.CylinderModel` (implements `uqkit.core.Model`)

* `CylinderModel(mode="steady"|"unsteady", level="level0"|"level1"|"level2", space, scalars=None, fields=None,
  mass="consistent"|"lumped", **numerics)`. Parameter names are a subset of `Ubar, nu, tilt, R, cx, cy, aspect, angle,
  H, L`. `fidelity` = level index.
* Holds only plain configs (picklable). It relies on the per-process cache of template mesh, spaces, operators and
  morpher (warm workers).
* Builds `FieldSpec`s from the **template** mesh (P1 vertices, `M1` weights, template `mesh_id`).
* Maps solver `Status` 1-to-1. Validates the finiteness and shapes of every declared output.
* `gradient(θ)`: exact S3 sensitivities for physics parameters in steady mode (chain rule to θ). Set it to `None` when
  geometry parameters are active, so calibration falls back to FD.
* `config()`: a canonical dict for study identity.
* Default boxes *(ref)*: steady `Ubar ∈ [0.10, 0.30], ν ∈ [0.75, 1.5]e-3, tilt ±0.3` (Re ≈ 7–40); unsteady
  `Ubar ∈ [0.75, 1.25], ν ∈ [0.9, 1.1]e-3, tilt ±0.3` (Re ≈ 68–139).

### 7.2 Studies (benchmarks/, with reports in docs/)

| Study | Design | Expected *(ref)* |
|---|---|---|
| Steady, 3 physics params (T1) | 64 Sobol, level 0, Newton or Picard | 21.5 s on 6 warm workers (Newton); CV Q² ≥ 0.9998 on cd, cl, dp, La; fields (rank 6) ≥ 0.99996; GP- and PCE-Sobol agree to 1e-3; calibration against a **level-1** truth recovers θ within ~2σ |
| Steady, 5-D geometry (T2) | 64 Sobol over Ubar, R, cy, aspect, angle | 64/64 OK; Q² dp 0.998, cd 0.994, La 0.991, cl 0.92 (aspect × angle interaction); fields 0.998 / 0.996 / 0.988 (vel/p/ω, rank 8); wide-box stress test: 7/16 `MESH_FAIL` recorded as data |
| Unsteady, 3 physics params (T1/T2) | 64 Sobol, level 0, T = 10, window [6, 10] | Q² St 0.99996, cd_mean 0.9998; mean/RMS fields 0.991–0.999; **instantaneous field at t = 10: Q² ≈ 0** (the phase pathology, reproduced on purpose); cycle surrogate vs a fresh solver run at a held-out point: period error 2e-5, field error 0.8 % (velocity) |
| Joint 7-D campaign across the bifurcation (T2) | 128 LHS over Ubar ∈ [0.2, 1.1], ν ∈ [0.9, 1.1]e-3, tilt ±0.3, R ∈ [0.04, 0.06], cy ∈ [0.16, 0.25], aspect ∈ [0.8, 1.25], angle ±0.3 | regime labels from the sign of Re λ₁ (steady Newton + stability, ≈ 5 s/point): 46 stable / 82 unstable; GP of Re λ₁ classifies 128/128 correctly; Re_c ∈ [36, 73] over the box; unsteady Q² St 0.996, cd_mean 0.993, cl_rms 0.986, vel_mean 0.991, ω_rms 0.964, 16-phase cycle 0.937 (rank 10, truncation-limited) |
| Unsteady calibration (T2) | 80 clean unsteady runs, 7-D, tempered SMC; observations: St, cd_mean, cl_rms, dp_mean ± 8 wake probes of vel_mean | LOO pooled 90 % coverage 0.91 (scalars) / 0.90 (scalars + probes); wake probes reduce the median |error|/box width for every parameter (e.g. cy 0.23 → 0.02) |
| Robust design (T3) | maximise the CVaR₀.₉ lower tail of steady c_D over (aspect, angle) s.t. P(shedding) ≤ 5 %, seeded by the campaign | 32 new runs; P(shed) 4.7 % at the robust optimum vs 42 % at the nominal optimum |

**Unsteady run-length policy (must, from the stability analysis)**: with `λ₁` from the steady state, period
`P = 2π/Im λ₁`, saturation time `t_sat = 1 + 8/Re λ₁`, `T = min(T_max, t_sat + 12 P)`, averaging start
`t_avg = min(max(t_sat, T − 8P), T − 3P)` (at least 3 periods), and `dt = 5e-4·min(1, 1/Ubar)`. Runs with `t_avg < t_sat` are flagged. Near-critical points (Re λ₁ < 0.1) do not saturate even with
`T_max = 80`. Flag them (`n_periods < 3`, `cl_growth ≠ 1`) and exclude them from training by default.

## 8. Difficulty register (read before designing; each item caused a real failure or a wrong number)

| # | Difficulty | Consequence if ignored | Mitigation |
|---|---|---|---|
| 1 | **Phase pathology**: vortex phase at fixed t moves arbitrarily with θ | instantaneous-field surrogates have Q² ≈ 0; 24–34 POD modes needed instead of 5–7 | phase-invariant outputs (§5.10); keep a synthetic travelling-wave test bed in uqkit that must fail on snapshots and succeed on invariants |
| 2 | **Hopf bifurcation** at Re_c ≈ 48.9 (this confined geometry; not 47), shifted to 36–73 by geometry | non-smooth maps; amplitude ∝ √(Re − Re_c); failed fits near onset | classify regimes with λ₁ (cheap); separate steady/unsteady surrogates; fluctuation QoIs need onset-aware features (Re λ₁ or √ terms); time-mean drag is continuous across onset (one GP over both regimes worked better: Q² 0.9977 vs 0.9958) |
| 3 | **Slow saturation near onset** | windows averaged over the transient; biased means; suspect runs | run-length policy from λ₁ (§7.2); stationarity diagnostics; flag and exclude |
| 4 | **Fractional-period bias** in means/RMS | sawtooth along parameter sweeps | integrate over complete periods; two-pass crossings |
| 5 | **Explicit-convection CFL** | blow-ups at high-Ubar corners | dt ∝ 1/Ubar; blow-up detection ⇒ `CFL_BLOWUP` row; a stress campaign showed a clean failure boundary at dt·Ubar ≈ 1e-3 *(ref)* |
| 6 | **Mesh topology changes** across geometry samples | fields not comparable; interpolation noise | template + stiffened harmonic morphing; guards ⇒ `MESH_FAIL` |
| 7 | **Wrong stiffening law** | folded cells at moderate deformations | distance-to-obstacle κ (§5.9); check quality at the P2 nodes of curved cells |
| 8 | **Accuracy at the cheap level** | lift ~2 % off; Δp and L_a mesh noise ~1e-3 | know the level gaps (§5.13); P2 root finding for L_a; probe points as mesh vertices; use level 1 for lift-type studies or as a fidelity axis |
| 9 | **Misattributed errors** | wasted effort (e.g. curving the boundary to fix a resolution error) | isolate factors (dt, geometry order, h) before concluding |
| 10 | **Reference values from memory** | wrong tests (e.g. unconfined Re_c, swapped Re conventions Ubar vs U_max) | check the source; record the source in the code |
| 11 | **Parallel throughput is memory-bound**: a time step streams ≈ 38 MB of factors, more than the L2/L3 cache | no gain beyond ~7 workers on 14 cores; 10× slowdowns with unpinned BLAS | 6–7 workers; pin threads; measure the scaling curve before planning campaign sizes |
| 12 | **Setup dominates cheap runs** | steady sample 5 s instead of 1.3 s | per-process cache of mesh, spaces, operators and morpher; warm workers |
| 13 | **Mesher non-determinism** (qhull, RNG) | hashes not reproducible across machines | seed; save the mesh with the run; `mesh_id`; never re-mesh silently |
| 14 | **GP fragility**: unscaled outputs, huge length-scale bounds, zero variance | over-confident intervals (coverage 0.5), zero-σ points | §6.3 hardening list |
| 15 | **PCE overfitting** in moderate dimension with few samples | spurious Sobol indices | CV on degree; sparse PCE; cross-check with GP-Saltelli |
| 16 | **Field-surrogate overconfidence** | calibration with sensors under-covers | add truncation variance |
| 17 | **Calibration without surrogate variance** | posteriors far too narrow | inflate the likelihood; LOO coverage test |
| 18 | **Identifiability**: dimensionless observations only see Re | posterior ridge Re = const | add dimensional observables (period, Δp) or field probes |
| 19 | **Unconverged chains** | wrong coverage; diagnostics that change at the 1e-11 perturbation level | start at the MAP; R̂ ≤ 1.05 and ESS ≥ 100 thresholds in reports; longer runs |
| 20 | **Inverse crime** | over-optimistic calibration | truth from a finer level |
| 21 | **Schema drift** | stale caches, mixed datasets | schema version in the hash; old schemas readable; datasets refuse mixed `mesh_id` |
| 22 | **Storage** | full space–time ≈ 16 MB/run at the fine level → 16 GB for 10³ runs | reduced outputs by default; full fields for a flagged subset |
| 23 | **Pressure splitting error** (IPCS pressure order 1) | pressure-based QoIs converge slowly in dt | acceptable at these dt; rotational IPCS if pressure outputs require it |
| 24 | **Unbounded inputs in cube-based GPs** | tail risk mis-estimated | Gaussian-coordinate warping |

## 9. Compute budget and escalation

### 9.1 Costs *(ref, one core)*

| Item | level0 | level1 | level2 |
|---|---|---|---|
| setup (mesh + operators) | 2.3 s | 4.2 s | 9.8 s |
| steady Newton solve (Re 20) | 0.8 s | 1.5 s | 3.9 s |
| eigen-solve (6 eigenvalues) | 3 s | 5 s | 13 s |
| `critical_reynolds` | 28 s | 48 s | 132 s |
| unsteady 2D-2 to T = 8 | ≈ 110 s | ≈ 235 s | ≈ 480 s |
| morph a sample | 0.3 ms | | |
| memory per worker | ≈ 0.1–0.2 GB | | budget ≈ 1.1 GB/worker if all 14 cores are used (COLAMD is 2–8× faster to factorise; MMD halves LU memory) |

Throughput: unsteady level-0 campaigns ≈ 2,500–7,000 runs/day on 6–7 workers (depending on T); the 128-point joint
campaign ≈ 3 CPU-h (≈ 30 min wall).

### 9.2 What escalates (and is out of scope)

| Change | Cost driver | Required upgrade |
|---|---|---|
| finer 2D meshes (> 3·10⁵ dofs) | LU fill and memory | AMG / block-preconditioned Krylov |
| Re > 200 | 3D transition | 3D, stabilisation (SUPG/VMS), MPI |
| 3D | dofs × 50–100 | iterative solvers, C++/MPI, a cluster executor |
| larger dt | CFL | OIFS / semi-Lagrangian convection, BDF2 |

### 9.3 Parked efficiency items (implement only if profiling shows they block)

HRZ-lumped projection instead of the mass solve (identical QoIs to 4 digits, −25 % time *(ref)*); OIFS to cut the
number of solves; ensemble-batched multi-RHS solves across samples that share matrices; a faster sparse direct solver.

## 10. Testing and reporting standards

* Fast `ufe` suite < 1 min; slow DFG/convergence tests marked `slow` (≈ 10 min); `uqkit` suite < 5 min.
* Contract tests on both sides: status codes, hash equality, `FieldSpec` round trip, the adapter passes
  `isinstance(model, Model)`, pickling, and execution through `LocalPoolExecutor(workers=2)`.
* Regression tests on reference QoIs (DFG bands, Re_c, verification orders) with stated tolerances.
* Every benchmark script writes its report (markdown table + figures) and is re-runnable. Reports state the machine,
  worker count, thread pinning, seeds, and whether each number is measured or estimated.
* `docs/DECISIONS.md` (uqkit) and `docs/DESIGN.md` (whole project): numbered decisions with context / choice /
  alternatives.

## 11. Work breakdown for parallel agents

### 11.1 Work packages

| WP | Content | Owns | Depends on | DoD (summary) |
|---|---|---|---|---|
| **W0** | repo skeleton, root `pyproject.toml`, lock, ruff/pytest config, **contract modules** (§3: `uqkit.core` types, `ufe.status`, `ufe.config` hashing), contract tests | root, `uq/uqkit/core`, `src/ufe/{status,config}.py` | — | install with one command; contract tests green |
| **S1** | mesh core + DistMesh + structured meshes + quality; FE (quadrature, P1/P2, spaces, affine and isoparametric maps, `form`); Poisson MMS, annulus test | `src/ufe/{mesh,fem}` (no morph) | W0 | §5.12 rows 1–2 |
| **S2** | Taylor–Hood operators, IPCS, steady Picard, forces, probes, cylinder case + levels + presets, runner, CLI, restart; Stokes/Kovasznay/Taylor–Green/inf–sup; DFG study | `src/ufe/{physics,solvers/ipcs.py,solvers/steady.py,cases,runner.py,qoi.py,verification.py}` | S1 | §5.12 all rows; DFG level 2 in all intervals; restart bit-identical |
| **S3** | Newton + globalisation + continuation; sensitivities; stability + `critical_reynolds` | `src/ufe/solvers/{steady,continuation,sensitivity,stability}.py` | S2 | §5.6–5.8 tests; Re_c within 0.5 % of 48.7 (level 0) |
| **S4** | Ellipse curve, template + morpher + guards, CaseSpec registry, geometry params | `src/ufe/mesh/morph.py`, `src/ufe/cases/spec.py` | S2 | §5.9 tests; morphed vs fresh within the stated tolerances |
| **S5** | unsteady QoIs, two-pass crossings, phase-cycle fit, online stats, `FieldGrid`, `M1` | `src/ufe/qoi.py` | S2 | synthetic periodic signals recovered exactly; smooth Re sweep (slow) |
| **U1** | designs | `uq/uqkit/design` | W0 | §6.1 |
| **U2** | reduction | `uq/uqkit/reduce` | W0 | §6.2 |
| **U3** | GP, PCE, field surrogate, validation | `uq/uqkit/{surrogate,validation}` | W0 (U2 for the field surrogate) | §6.3 incl. the hardening list |
| **U4** | sensitivity | `uq/uqkit/sensitivity` | U1, U3 | Ishigami within CI; field Sobol recovers a known per-node structure |
| **U5** | calibration | `uq/uqkit/calibrate` | U3 | conjugate posterior by every engine; SBC |
| **U6** | robust optimisation | `uq/uqkit/robust` | U3 | §6.6 known optima |
| **U7** | multi-fidelity | `uq/uqkit/multifid` | U3 | §6.7 |
| **U8** | synthetic test beds (analytic functions, fields on irregular weighted nodes, phase pathology, failure injection) | `uq/uqkit/testing` | W0 | used by U1–U7 |
| **I1** | adapter + steady study | `src/ufe/uq.py`, `benchmarks/` | S2, W0, U1–U4 (+S3 for gradients) | §7.1; steady study row of §7.2 |
| **I2** | geometry + unsteady + joint campaign + unsteady calibration | `benchmarks/`, `docs/` | S3–S5, U5, I1 | §7.2 rows 2–5 |
| **I3** | robust / multi-fidelity studies, figures | `benchmarks/`, `tools/` | U6/U7, I2 | §7.2 row 6 |

### 11.2 Waves (maximum safe parallelism)

1. **W0** (orchestrator, alone; freezes the contract).
2. **S1 ∥ U1 ∥ U2 ∥ U3 ∥ U8** (U3 field surrogate after U2).
3. **S2 ∥ U4 ∥ U5** → **gate**: DFG + verification ladder + UQ known answers.
4. **S3 ∥ S4 ∥ S5 ∥ U6 ∥ U7** → **I1** as soon as S2 + U3 pass (integration probe early: it validates the contract on
   real data before the solver track finishes).
5. **I2**, then **I3**.

Rules: disjoint ownership; one owner for `pyproject.toml`/lock (W0/orchestrator); a worker requests new dependencies
in its report; every merge requires both suites green and ruff clean; independent re-verification of each WP's
headline numbers by someone other than its author before it counts as done.

## 12. Experiment scoring (to compare builds across effort levels and workflows)

| Dimension | Measure |
|---|---|
| Correctness gates | count of DoD items met (§5.12, §5.13, §6, §7.2), each re-verified independently |
| Accuracy | DFG quantities in the intervals per level; Re_c; verification orders |
| UQ quality | CV Q² and 90 % coverage on the §7.2 studies; LOO calibration coverage |
| Robustness | fraction of corner samples ending with a correct status (no crash, no NaN-as-OK) |
| Cost | wall time per run and per study; tokens / agent time spent; number of human interventions |
| Engineering | tests count and runtime; ruff; LOC (reference build: `ufe` ≈ 4.8k source + 1.3k tests; `uqkit` ≈ 9.5k source + 4.1k tests); docs completeness; honesty of the build log (measured vs estimated) |

## 13. References

Schäfer & Turek (1996), *Benchmark computations of laminar flow around a cylinder*, NNFM 52 · Nabh (1998) spectral
2D-1 values (FeatFlow benchmark pages) · Persson & Strang (2004), *A simple mesh generator in MATLAB* · Guermond,
Minev & Shen (2006), *An overview of projection methods for incompressible flows* · Kovasznay (1948) · Saltelli et al.
(2010) and Jansen (1999), Sobol estimators · Haario et al. (2001), adaptive Metropolis · Goodman & Weare (2010),
ensemble sampler · Del Moral, Doucet & Jasra (2006), SMC samplers · Iglesias, Law & Stuart (2013), EKI ·
Talts et al. (2018), SBC · Rockafellar & Uryasev (2000), CVaR · Peherstorfer, Willcox & Gunzburger (2016), MFMC ·
Kennedy & O'Hagan (2000), Le Gratiet (2014), co-kriging · Rasmussen & Williams (2006), GPs · Blatman & Sudret (2011),
sparse PCE.

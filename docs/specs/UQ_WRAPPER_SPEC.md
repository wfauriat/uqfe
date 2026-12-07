# UQ wrapper — specification draft v0.1 (no code yet)

Purpose: a **solver-independent** Python library for uncertainty quantification on scalar *and field* outputs
(DoE, field reduction, surrogates, sensitivity, Bayesian calibration, robust optimisation, multi-fidelity).
It is developed and tested **in isolation on synthetic data** and meets the FE solver only through the data
contract of §2. Status: draft for review; nothing here is implemented.

## 0. Principles and rules

1. **Independence.** The package never imports `toy/`, `bench/` or any solver code. The solver side provides a `Model` (§2.4); everything else is arrays + a few descriptors.
2. **One backbone:** `ParamSpace` → `Model` → `Result` → `Dataset`. Surrogates implement the same `Model`-like interface, so sensitivity, calibration and optimisation never care whether they hit the PDE or a surrogate.
3. **Fields are first-class but mesh-agnostic.** A field is an array on a fixed set of nodes plus a `FieldSpec` carrying the L2 inner product (§2.2). Mesh topology never enters the UQ code.
4. **Everything is seeded, serialisable and versioned** (`schema_version`, config hash, code version).
5. **Failure is data.** Failed runs carry a `Status`; every method states how it treats them (default: excluded, counted, reported).
6. **Re-code what matters, borrow what is generic.** Allowed dependencies: `numpy`, `scipy` (incl. `scipy.stats.qmc`, `scipy.optimize`, `scipy.linalg`), `scikit-learn` (generic regressors, cross-validation helpers, baselines/cross-checks), `matplotlib` (reporting only, optional import). **Not allowed:** PyMC, emcee, GPy/GPyTorch, chaospy, SALib, UQpy, OpenTURNS or similar; GP, PCE, POD/KLT, Sobol/Morris, MCMC/SMC/EKI, robust-opt wrappers are written here (sklearn/scipy versions may be used *as test oracles*).
7. **Python ≥ 3.11, numpy-first.** No numba in v1 (optional later). Type hints, docstrings stating the equations/references used.
8. **Tests prove correctness on known answers** (§6), run in < 5 min total, no network, deterministic.

Layout (name `uqkit` is a placeholder):

```
uq/
  uqkit/{core,design,reduce,surrogate,sensitivity,calibrate,robust,multifid,exec,report}/
  tests/        examples/        README.md
```

## 1. Scope and non-goals

In: everything in §3–§5. Out (for now): any solver code or mesh handling, neural-network surrogates beyond a thin sklearn wrapper,
distributed execution (Slurm) — only an `Executor` protocol and a local process pool, 3D-specific features, GUI.

## 2. Data contract (to be frozen early; everything else may evolve)

### 2.1 Parameters

```python
class Role(Enum): UNCERTAIN, DESIGN, CALIBRATE, NUISANCE          # one model, many studies

@dataclass(frozen=True)
class Param:
    name: str
    dist: Distribution          # Uniform(a,b) | Normal(mu,s) | TruncNormal | LogNormal | Beta | Discrete/Categorical(levels)
    role: Role = Role.UNCERTAIN
    group: str | None = None    # e.g. "inflow_kl": KL coefficients of one random input field
    unit: str = ""

class ParamSpace:
    params: tuple[Param, ...]; names; d
    def select(self, role) -> "ParamSpace"
    def from_unit(self, U) -> Theta        # inverse-CDF transform, U in [0,1]^d  (canonical internal coordinates)
    def to_unit(self, Theta) -> U
    def logpdf(self, Theta) -> ndarray     # prior density (used by calibration)
    def sample(self, n, rng) -> Theta
    def groups(self) -> dict[str, FieldInputSpec]   # random input fields via KL: mean, basis (n_nodes_in x k), eigenvalues
```
Canonical internal coordinates for DoE and surrogates: the unit cube (or standard normal for Gaussian parameters).
Correlated inputs: Rosenblatt/Nataf transform as an optional `Dependence` object (v2).

### 2.2 Fields — the mesh data model (the one important choice)

```python
@dataclass(frozen=True)
class FieldSpec:
    name: str
    n_nodes: int
    n_comp: int = 1                      # e.g. (u, v) -> 2
    weights: sparse SPD (n_nodes x n_nodes) | ndarray (n_nodes,)    # L2 mass matrix / lumped weights: <a,b> = sum_c a_c^T W b_c
    coords: ndarray (n_nodes, dim) | None   # REFERENCE (template-mesh) coordinates: plotting + observation operators only
    t: ndarray (nt,) | None              # time axis if time-resolved (fixed length across samples; ragged unsupported in v1)
    mesh_id: str                         # hash of the discretisation; datasets refuse to mix different mesh_ids
    layout: Literal["template_dof", "grid"]
```
Array convention: one sample = `(n_nodes, n_comp)` or `(nt, n_nodes, n_comp)`; a dataset stores `(n, ...)`.
All reduction/error metrics use `W`-inner products, so modes and errors do not depend on mesh grading.
Geometry-varying cases: fields live on the **template mesh dofs** (fixed length, no masking); `weights` is the reference-mesh mass matrix
(documented approximation; physical-space weighting can be provided as another `FieldSpec` view). Resampling to a physical grid is *not* a UQ concern:
the solver side supplies `ObservationOperator`s (sparse `H`, n_obs × n_nodes) when calibration needs sensors.

### 2.3 Results and datasets

```python
class Status(IntEnum): OK=0; CFL_BLOWUP=1; MESH_FAIL=2; NO_CONVERGENCE=3; TIMEOUT=4; OTHER=9

@dataclass
class Result:
    scalars: dict[str, float]
    fields: dict[str, ndarray]            # keyed by FieldSpec.name
    status: Status = Status.OK
    cost: float = nan                     # wall-clock seconds
    meta: dict = {}                       # schema_version, config_hash, code_version, seed, fidelity, message

class Dataset:                            # append-only, resumable, memory-mappable
    space: ParamSpace; scalar_names: list[str]; field_specs: dict[str, FieldSpec]
    theta (n,d); U (n,d); scalars (n,m); fields[name] (n,...); status (n,); cost (n,); fidelity (n,); meta
    def append(self, thetas, results); def valid(self) -> mask; def subset(idx); def split(frac, rng, stratify=None)
    def save(path) / load(path, mmap=True)      # v1 format: directory of .npy + manifest.json (zarr/HDF5 later behind the same API)
```

### 2.4 Model

```python
class Model(Protocol):
    space: ParamSpace; scalar_names: list[str]; field_specs: dict[str, FieldSpec]
    fidelity: int; cost_estimate: float                 # for multi-fidelity budgeting
    def evaluate(self, theta: ndarray) -> Result
    # optional: evaluate_batch(Theta) -> list[Result];  gradient(theta) -> dict[name, ndarray]
```
Models must be **picklable or constructible from a picklable factory** (process pools use `spawn`). The solver adapter lives on the solver side.

## 3. Components and public interfaces (sketch, not final)

| Component | Interface | v1 implementations |
|---|---|---|
| **Design** | `generate(space, n, rng, existing=None) -> U`; `augment(...)` | MC, LHS (+ maximin optimisation), Sobol/Halton (scrambled, `scipy.stats.qmc` allowed), full factorial, Morris trajectories, Saltelli/Jansen matrices (A, B, ABᵢ), sequential augmentation (maximin; surrogate-variance acquisition); quality metrics (discrepancy, maximin distance, projection) |
| **Reducer** | `fit(X, spec, rank=None, tol=None)`, `encode`, `decode`, `energy`, `modes` | weighted PCA/POD (snapshot method + randomized SVD), KLT with mean removal, space–time POD for `(nt, n_nodes)` data, KL of input random fields from a covariance kernel; truncation by energy and by downstream-error criterion; reconstruction-error report |
| **Surrogate** | `fit(U, Y, noise=None)`, `predict(U, return_std=False)`, optional `gradient(U)`, `loo_residuals()` | own GP (ARD RBF/Matérn, marginal-likelihood fit with restarts, multi-output on shared kernel or independent, closed-form LOO), own PCE (orthonormal Legendre/Hermite, total-degree & hyperbolic truncation, sparse via OMP/LARS-style selection, analytic moments and Sobol), kernel ridge/RBF baseline, thin sklearn wrapper |
| **FieldSurrogate** | `Reducer` + `Surrogate` on coefficients; `predict_field(U)` with error budget | composed; reports truncation + regression error separately |
| **Validation** | `kfold`, `holdout`, `loo`; metrics | RMSE/NRMSE, Q², field-wise W-weighted error maps, predictive-interval coverage, calibration curves, CRPS |
| **Sensitivity** | works on a `Model` or a `Surrogate` | Morris (μ*, σ), Sobol first/total/second order (Saltelli/Jansen estimators + bootstrap CIs, convergence with N), PCE-analytic Sobol, HSIC with permutation test, active subspaces (gradients or finite differences), **field outputs: per-node Sobol maps and generalised (aggregated) Sobol indices** |
| **Calibration** | `ForwardMap` (Model/Surrogate ∘ `ObservationOperator`), `NoiseModel` (iid/diag/correlated, optionally estimated), prior from `ParamSpace`, `LogPosterior` | MAP (scipy), Laplace, adaptive Metropolis (Haario), affine-invariant ensemble sampler, HMC (when gradients exist), tempered SMC (multimodality + evidence), ensemble Kalman inversion / ES-MDA; surrogate predictive variance added to the likelihood; diagnostics: R̂, ESS, autocorrelation, posterior predictive checks, **simulation-based calibration (SBC)**; inverse-crime guard: truth generated by a different-fidelity model |
| **Robust optimisation** | `RobustProblem(design_space, uncertain_space, J, constraints, risk)` | risk = mean, mean+κσ, quantile, CVaR (Rockafellar–Uryasev), P(constraint violation); sample-average approximation with fixed QMC sample (common random numbers) → `scipy.optimize` (SLSQP, trust-constr, differential evolution); GP-based Bayesian optimisation (EI) for expensive models; surrogate in the joint (design, uncertain) space |
| **Multi-fidelity** | `MultiFidelityModel(levels, costs)` | MFMC / MLMC control-variate estimators with optimal sample allocation, co-kriging (AR1, Kennedy–O'Hagan) on top of the own GP, discrepancy models; cost accounting |
| **Study / Executor** | `Study(model, design, store).run(executor, n)`; `Executor.map(fn, items)` | local `spawn` process pool (workers, BLAS threads = 1), serial executor; resumable via config hash; failures recorded; progress log. Slurm executor = later |
| **Report** | `figures.*` | scree/energy, parity plots with intervals, sensitivity bars and field maps, convergence of indices with N, trace/corner plots, posterior-predictive field comparison; matplotlib optional import |

## 4. Mesh/field handling rules (what the UQ side may and may not assume)

* May assume: fixed `n_nodes` per `FieldSpec`, SPD `weights`, optional `coords` (reference), fixed time axis.
* May not assume: element type, connectivity, dimension 2, uniform grid, that `weights` is diagonal.
* Never interpolates fields between meshes; a `Dataset` refuses mixed `mesh_id`s.
* Observation operators, resampling and plotting of fields on physical geometry are provided by the **solver-side adapter**.
* Phase pathology (vortex shedding) is a *data* issue handled by the solver-side post-processing (phase-invariant outputs). The UQ library only has to be *robust to it* (§6.3 reproduces it synthetically, so we know surrogates fail on it and succeed on invariant representations).

## 5. Work packages (each independently specifiable; sizes ≈ lines of code incl. tests)

| WP | Content | Acceptance (all on synthetic data) | Size |
|---|---|---|---|
| U0 | `core`: Param/ParamSpace/transforms, FieldSpec, Result, Status, Dataset (save/load/mmap/append), Model protocol, config hashing, `exec` (serial + local pool), test fixtures | round-trip of datasets; transform inverses; resume after kill; pool results identical to serial | 700 |
| U1 | `design`: all samplers, quality metrics, augmentation | space-filling metrics beat MC; Saltelli matrices structurally correct; augmentation keeps the existing points | 500 |
| U2 | `reduce`: weighted PCA/POD, KLT, space–time POD, input KL | matches Eckart–Young optimum and an sklearn SVD oracle; weighted case correct on **non-uniform node weights**; reconstruction error vs rank | 600 |
| U3 | `surrogate`+`validation`: GP, PCE, baselines, FieldSurrogate | GP reproduces training data (noise-free), LOO formula = brute force; PCE exact for polynomials; field surrogate error budget adds up | 1,200 |
| U4 | `sensitivity` | analytic Sobol indices of Ishigami and Sobol-g recovered within CI; Morris ranking correct; field Sobol maps recover a known per-node structure | 800 |
| U5 | `calibrate` | conjugate linear-Gaussian posterior recovered by every engine; banana/bimodal targets for samplers; SBC passes; surrogate-variance inflation widens posteriors as expected | 1,200 |
| U6 | `robust` | closed-form CVaR/newsvendor-type problems; Branin/Rosenbrock for BO; SAA with common random numbers is deterministic | 600 |
| U7 | `multifid` | variance reduction observed on analytic fidelity hierarchies; co-kriging beats single-fidelity at equal cost | 700 |
| U8 | synthetic benchmark suite + example studies (shared test beds, §6) | the end-to-end examples in `examples/` run in minutes and produce the standard figures | 800 |
| U9 | `report` | every standard figure renders headless | 400 |

Total ≈ 7,500 lines. Dependencies: U0 first; then U1, U2, U3 in parallel; U4 needs U1+U3; U5 needs U3; U6 needs U3; U7 needs U3; U8/U9 grow with each.

## 6. Synthetic test beds (the only data the library sees until integration)

1. **Scalar analytic functions:** Ishigami, Sobol g-function, Borehole, Branin, Rosenbrock, linear-Gaussian forward maps, a polynomial of known degree.
2. **Synthetic fields on arbitrary node sets** (random points + lumped weights, and a graded 2D mesh with a consistent mass matrix):
   Gaussian blobs with θ-dependent centre/width/amplitude; 1D advection–diffusion analytic solution; a **Darcy-like problem** (1D/2D diffusion with a KL-parametrised random coefficient, tiny tridiagonal/banded solver inside the test code);
   `u(x; θ) = Σ_k a_k(θ) cos(k(x − c(θ)t) + φ_k(θ))`-type travelling waves.
3. **The phase pathology, reproduced:** a travelling-wave field whose frequency depends on θ, observed at fixed t (surrogates must *fail* here) and via mean / RMS / harmonic-amplitude representations (surrogates must *succeed*). This is the test that justifies the solver-side output design.
4. **Failure injection:** random `Status != OK` rows, NaN fields, to test the failure semantics.

## 7. Quality gates

`pytest` green; fixed seeds with statistical tolerances stated per test; ruff clean; public API documented; each method has (a) a known-answer test, (b) a convergence/behaviour test, (c) a failure-mode test; benchmark scripts live in `examples/` and never in the test suite.

## 8. Integration (later, orchestrator-owned)

After U0–U3 are accepted: a *solver-side adapter* (outside this package) wraps the toy solver as a `Model`, ingests the existing `toy/results/*.npz` as a first real `Dataset` (scalar histories → QoIs; snapshots → fields on the template mesh with the mesh mass matrix as `weights`), and the first real study runs.
Until then the UQ library and the solver evolve independently.

## 9. Working agreement for a dedicated session / sub-agents

* Work only under `uq/`; do not touch `toy/`, `bench/`, `PLAN.md`, or `pyproject.toml`/`uv.lock` (list any new dependency in the report; the orchestrator adds it).
* Branch `uq-wrapper` (never `uqfe` directly); small commits per WP; tests green before each commit.
* Per WP, report in ≤ 15 lines: what was built, tests added, known gaps, interface changes requested. Changes to §2 (the contract) require orchestrator sign-off.
* Stop and ask when a requirement is ambiguous or the contract looks wrong; do not invent mesh or solver knowledge.

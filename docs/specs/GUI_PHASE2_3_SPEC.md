# SPEC: `ufe_gui` Phase 2 (campaigns, surrogates, sensitivity) and Phase 3 (calibration, robust optimisation)

Version 1.0 (2026-12-09). Written for an implementing agent that has **not** seen the conversation that produced
Phase 1. It is self-contained: read it fully, then the files listed in §1.3, before writing code.

---

## 0. Summary

Phase 1 (done, commit `e0b6e1a` on branch `claude/confident-volta-5ryujn`) gives a PySide6 desktop GUI for a single
solver run: **1 Case** (set-up and mesh preview) and **2 Run and fields** (run in a child process, live forces, field
viewer). Phases 2 and 3 add four tabs that put the owned UQ library `uqkit` behind the same GUI:

| Phase | Tab | Purpose | `uqkit` modules used |
|---|---|---|---|
| 2 | **3 Campaign** | parameter space, design of experiments, run a resumable campaign, inspect the dataset | `core`, `design`, `exec` |
| 2 | **4 Surrogates and sensitivity** | scalar and field surrogates with cross-validation, slice explorer, Sobol / Morris / HSIC, field Sobol maps | `surrogate`, `reduce`, `validation`, `sensitivity` |
| 3 | **5 Calibration** | Bayesian calibration from synthetic or entered observations, diagnostics, predictive checks | `calibrate` |
| 3 | **6 Robust optimisation** | risk-averse design under uncertainty with constraints, verification by the solver | `robust` |

The GUI adds **no numerical method**. Every number comes from `ufe` or `uqkit`, called through a Qt-free backend.

---

## 1. Context

### 1.1 The project
An owned stack, built bottom-up in Python on numpy / scipy / numba / matplotlib:
* `ufe` (`src/ufe/`): 2D incompressible Navier–Stokes finite elements (P2/P1 Taylor–Hood, IPCS time stepping,
  Newton steady solver, exact parametric sensitivities, linear stability). Own mesh generator: DistMesh template, plus
  harmonic morphing for geometry changes with fixed topology. Case: DFG cylinder-in-channel benchmark (von Kármán street).
* `uqkit` (`uq/uqkit/`, its own package): solver-independent UQ. 308 tests.
* `ufe.uq.CylinderModel` (`src/ufe/uq.py`): **the only bridge** between the two. It is a `uqkit.core.Model`
  (`evaluate(theta) -> Result`), and `default_space(mode, include_geometry=...)` gives a matching `ParamSpace`.
* `ufe_gui` (`src/ufe_gui/`): Phase 1 GUI. `docs/GUI.md` describes it.

### 1.2 Hardware and costs (measured, one core per run, level0 mesh: 1568 vertices, 2939 cells)
| Run | Wall time |
|---|---|
| steady Newton (Re 20–45) | 1.5–2.5 s; about 12–15 s with 3 eigenvalues (`stability=3`) |
| unsteady IPCS, DFG 2D-2 to T = 8 (16 000 steps, dt 5e-4) | about 50 s; cost ≈ 3.7e-3 s per step on level0 |
| level1 / level2 | about 2.5× / 9× level0 (steady: 2.5 s / 6 s) |
Target machine: a 14-core, 16 GB workstation (Linux). Campaigns of 10²–10³ steady runs, or about 10² unsteady runs, must
fit. The development VM may have only 2–4 cores.

### 1.3 Read first
1. `docs/GUI.md`, then `src/ufe_gui/backend.py`, `run_tab.py`, `case_tab.py`, `app.py`, `tests/test_gui_*.py`.
2. `src/ufe/uq.py` (`CylinderModel`, `default_space`, `_config_for`).
3. **Reference recipes**: the GUI does in clicks what these scripts do in code. Copy their call sequences.
   * `benchmarks/s6_steady_study.py`: Study + LocalPoolExecutor, GP k-fold CV, FieldSurrogate CV, GP Sobol,
     PCE Sobol, field Sobol, calibration with surrogate (tempered SMC) and with the solver (Laplace + exact Jacobian).
   * `benchmarks/u5_unsteady_study.py`: unsteady calibration, all engines, wake sensors.
   * `benchmarks/u6i_cylinder_robust.py`: robust design on the cylinder (CVaR objective, quantile constraint on
     `lambda1_re`, `surrogate_saa` seeded with an existing dataset, verification).
   * `benchmarks/u6b_*_demo.py`: `bayes_opt`, `surrogate_risk`, `surrogate_saa` on analytic problems.
   * `benchmarks/campaign_analysis.py`: regime split (steady vs shedding), per-regime surrogates.
4. `uq/docs/DECISIONS.md` (design decisions D1–D26 of `uqkit`) and `PLAN.md` addenda A.16–A.21.

---

## 2. Ground rules (non-negotiable)

| # | Rule |
|---|---|
| R1 | **No new numerical code** in `ufe_gui`. Fitting, sampling, sensitivity, calibration and optimisation are calls to `uqkit`, and solves are calls to `ufe`. If something is missing in `uqkit`, stop and report it (§9); do not re-implement it in the GUI. |
| R2 | Allowed dependencies: those already in `pyproject.toml` plus PySide6 (extra `gui`). No new packages (no pandas, seaborn, psutil, pyqtgraph, …). scikit-learn must not be used in the GUI. |
| R3 | **Layering**: Qt-free backend modules (`backend*.py`) are the only GUI modules that import `ufe` or `uqkit`. Tab modules import the backend only. Backend modules never import PySide6. |
| R4 | **Nothing slow on the GUI thread.** Anything that can take more than about 0.3 s (solver runs, campaigns, GP fits with restarts, Sobol on surrogates, MCMC, optimisation) runs in a **child process** (spawn) through the generic job of §3.2, with progress, a final state, and a hard cancel. Mesh building may stay in a QThread, as in Phase 1. |
| R5 | **Failures are data.** Solver failures keep their `Status` (`CFL_BLOWUP`, `MESH_FAIL`, `NO_CONVERGENCE`, …). Every analysis states how many rows it used and why it dropped the others, on screen and in what it saves. No silent NaN. |
| R6 | **Reproducible.** Every campaign or analysis is defined by a JSON-serialisable config (including seeds). The GUI shows its hash and saves it next to every result. Saved results are `.npz` / `.json` **without pickles**. Surrogates are refitted from dataset + config rather than pickled. |
| R7 | Changes to `ufe` or `uqkit` are limited to §8 (small, tested, listed in the report). The existing test suites must stay green. |
| R8 | **Tests**: every backend function has Qt-free tests; every tab has offscreen Qt tests. Qt tests are *skipped with the reason shown* when PySide6 or the Qt libraries are missing, and *fail* when `UFE_REQUIRE_GUI=1` (copy the guard in `tests/test_gui_app.py`). Total added fast-test time ≤ 120 s; anything longer is `@pytest.mark.slow`. `ruff check src tests` must be clean. |
| R9 | Git: work on branch `claude/confident-volta-5ryujn` (or a branch from it); never push to `main`; never merge or copy code from branch `autom-build` (a separate experiment, kept apart on purpose). Small commits per work package (§7). |
| R10 | Do not change Phase 1 behaviour except as §3 requires (refactors that keep `tests/test_gui_*.py` green are fine). |

---

## 3. Architecture extensions (do these first: work package P2.0)

### 3.1 Module layout
```
src/ufe_gui/
├── backend.py            (Phase 1)  + ProcessJob (generalised from RunJob; RunJob keeps its API)
├── backend_study.py      NEW  model factory, parameter-space editing, design catalogue, StudyJob, dataset I/O
├── backend_analysis.py   NEW  surrogate specs, CV, slice predictions, sensitivity runs, field-surrogate fields
├── backend_calib.py      NEW  observation/noise/prior set-up, CalibrationJob, posterior summaries   (Phase 3)
├── backend_robust.py     NEW  robust problem builder, RobustJob, verification runs                    (Phase 3)
├── state.py              NEW  AppState(QObject): the session (current space, dataset, surrogates, results)
├── widgets.py            NEW  shared widgets: ParamTable, ProgressStrip, ResultTable, SliderPanel, CornerPlot
├── campaign_tab.py, surrogate_tab.py            (Phase 2)
└── calib_tab.py, robust_tab.py                  (Phase 3)
```

### 3.2 Generic process job (`backend.ProcessJob`)
Generalise Phase 1's `RunJob` into `ProcessJob(target: str, payload: dict)`:
* `target` is a **dotted import path** of a top-level, Qt-free function `fn(payload, emit) -> result`, so it can be
  imported in a spawned child. `emit(dict)` sends progress events (throttled by the function itself: at most about 10 per second).
* The result must be picklable and built from plain types / numpy arrays / dataclasses defined in backend modules.
* States: `running`, `done`, `error` (traceback kept), `cancelled`, `crashed` (child died without reporting).
  Same `poll()`, `wait(timeout)`, `cancel()`, `elapsed` as `RunJob`. Re-express `RunJob` on top of it, keeping its API and tests.
* **Cancel must not leave orphans.** Campaign children own a `LocalPoolExecutor` with worker processes. `cancel()`
  must terminate the whole tree. Suggested approach: the child runs the pool inside a `try/finally` that shuts it
  down, and installs a SIGTERM handler that raises `SystemExit`. `cancel()` sends SIGTERM, waits up to 5 s, then
  SIGKILL. Test it (count child PIDs via `/proc` on Linux, or have the job report its worker PIDs in a `setup` event).
* Scripts started from stdin cannot spawn (spawn re-imports `__main__`). Tests and tools must be files.

### 3.3 Session state (`state.AppState`)
A `QObject` owned by `MainWindow` and passed to every tab. It holds the active `ParamSpace`, the active `Dataset` (plus
its store path and the model config), fitted surrogates by name (with their config), and the latest
sensitivity / calibration / robust results. It emits `space_changed`, `dataset_changed`, `surrogates_changed`,
`result_ready(kind, obj)`. Tabs never reach into each other: they talk through `AppState`. The Phase 1 tabs keep
working without it.

### 3.4 Shared display rules
* Parameters are shown in **physical units** with their name and distribution. Unit-cube values are internal only.
* Every result panel shows: the config hash (16 hex characters), rows used / total, failure counts by status, wall time.
* Plots use `canvas.PlotPanel` (themed Matplotlib + toolbar). Fields reuse `run_tab.FieldViewer` or a
  `FieldViewer`-compatible panel, on the level's template mesh (`ufe.cases.cylinder_channel.template_mesh` /
  `make_mesh(MeshConfig(level=...))`). The mesh comes from the backend, never imported in a tab.
* Long tables: a `QTableView` with a model, not `QTableWidget`, above about 2,000 rows.

---

## 4. Phase 2

### 4.1 Tab 3 Campaign

**Model panel**
* Mode: steady / unsteady `CylinderModel`. Mesh level (`level0` default; `level1`/`level2` show a cost warning).
* Steady options: `stability` (0–4 eigenvalues; when > 0 the scalars include `lambda1_re`, `lambda1_im`, `St_lin`,
  `stable`). Unsteady options: `T`, `t_avg`, `dt` (default: `dt = 5e-4 * min(1, 1/Ubar_max)`, as
  `benchmarks/run_campaign.py` does), `cycle_phases`, `require_shedding`.
* Outputs: the scalar list (checkboxes, defaults as in `CylinderModel`) and fields (steady: `vel`, `p`, `omega`;
  unsteady: `vel_mean`, `vel_rms`, `p_mean`, `omega_mean`, `omega_rms`, `vel_cycle`, `omega_cycle`).
* **Solver-free test models** in a "Test model" drop-down: `uqkit.testing.IshigamiModel`,
  `SyntheticFieldModel`, and `FlakyModel` wrapping either. They make every tab usable and testable in seconds.

**Parameter-space panel** (`widgets.ParamTable`)
* Starts from `default_space(mode, include_geometry=...)`. One row per supported parameter
  (`ufe.uq.SUPPORTED_PARAMS`): include checkbox, distribution (`Uniform`, `Normal`, `LogNormal`, `TruncNormal`),
  its parameters, nominal value. Excluded parameters become **fixed** values (`Study(..., fixed=...)`).
* Validation shown inline: geometry bounds checked by a mesh preview of the box corners (2^d corners when d ≤ 4,
  otherwise 16 random corners) through `backend.mesh_preview`. A failing corner is shown, not hidden; the user may
  keep it, and failures then become data.
* Re range of the box shown (min/max over corners), with a warning when the box straddles the Hopf point
  (Re ≈ 48.7 for the DFG circle; geometry-dependent otherwise): steady and unsteady regimes mixed → suggest a
  stability-labelled campaign (`stability > 0`) and a regime split in Tab 4.

**Design panel**
* Designs: `Sobol` (default), `LatinHypercube(optimize=…)`, `Halton`, `MonteCarlo`, `MorrisTrajectories(levels, r)`.
  `n`, seed. A 2-D projection plot of the plan (pair selector) via `uqkit.design.describe` metrics (discrepancy / min
  distance) shown as text.
* **Cost estimate before launch**: n × per-run estimate ÷ workers. The per-run estimate comes from a pilot run at the
  nominal point (button, runs through `ProcessJob`) or the table of §1.2. Show "about X min on W workers" and the
  memory estimate (about 150 MB per worker).

**Run panel**
* Store directory: `runs/gui_studies/<name>/` (default name from the config hash). Workers: 1 … `os.cpu_count()`
  (default `cpu_count - 1`). `chunk_size` (default `Study`'s).
* `StudyJob` (= `ProcessJob` running `Study(model, design, store, seed, fixed=…).run(LocalPoolExecutor(workers), n)`).
  `Study.run` has no progress callback. Progress is the row count of `DatasetStore(store).n_rows`, polled by the
  parent every second (the store is written after every chunk). If that is too coarse, see §8 (optional callback).
* **Resume**: re-opening a store with the same model and design config continues (Study semantics). A config
  mismatch is shown as an error with the differing keys, not overwritten.
* Live: progress bar, rows done / n, failures by status, ETA, a scatter of finished points coloured by an output.
* Cancel (no orphans, §3.2). Work lost on cancel is at most one chunk.

**Dataset panel**
* Table: row index, parameters (physical), status, cost, selected scalars. Filter by status. Export CSV (stdlib `csv`).
* Open an existing store (`DatasetStore(path).load()`), including stores made by the benchmark scripts
  (e.g. `runs/s6_steady`).
* Import the joint campaign: `campaign/design_stability.csv` (+ `campaign/results.csv`) as a scalar-only `Dataset`.
  Fields only if `campaign/runs/<hash>/fields.npz` exist (workstation only; they are not in git). The space is the
  campaign box (7 parameters: `Ubar nu tilt R cy aspect angle`, all Uniform; bounds: `BOX` in `benchmarks/campaign_design.py`).
* "Open this row as a single run": build the `RunConfig` with `CylinderModel._config_for(theta)` (make it public, §8)
  and send it to Tab 1 / Tab 2 (the user then presses Run). This is how a user inspects the flow of any campaign point.

### 4.2 Tab 4 Surrogates and sensitivity

**Data selection**: the active dataset. Choose outputs (scalars, fields). Failed rows are excluded and their counts
shown. Optional **regime split**: by a boolean or sign column (`stable`, `lambda1_re > 0`, unsteady `is_shedding` /
status), fitting separate surrogates per regime (as `benchmarks/campaign_analysis.py`).

**Scalar surrogates**
* `GaussianProcess(kernel ∈ {matern52, matern32, rbf}, noise_variance ∈ {0, 'learn'}, shared_kernel, n_restarts,
  seed)` and `PolynomialChaos(degree, basis, q, method)`. Inputs are the dataset's `U` (unit cube). Basis choice
  follows the distributions (Legendre for Uniform, Hermite for Normal), as `pce_sobol` does.
* Validation: `uqkit.validation.kfold` (k = 5 default) or `loo`. Table per output: Q², NRMSE, 90 % coverage (GP),
  with a traffic-light (Q² ≥ 0.95 green, 0.8–0.95 amber, < 0.8 red). Parity plot with ±2σ bars, coloured by fold.
* **Slice explorer** (`widgets.SliderPanel`): one slider per parameter in physical units, at the nominal point by
  default. It shows predictions ± 2σ of all selected outputs and 1-D cuts through the current point for every parameter
  (d small plots), with training points within a band of the cut overlaid. Must update interactively: prediction for
  one point plus d cuts of 50 points runs in-process (GP predict is fast). Throttle to 20 Hz.

**Field surrogates**
* `FieldSurrogate(FieldPCA(center=True), lambda: GaussianProcess(...), rank=… or energy=…)` fitted with the field's
  `FieldSpec` (mass-weighted). Energy curve (`FieldPCA.cumulative_energy`) with the chosen rank marked. CV Q² in the
  field's norm (reuse `_field_cv_q2` from `benchmarks/s6_steady_study.py`, moved to the backend). `error_budget()`
  shown (truncation vs regression).
* Field explorer: the slider point → `predict_field` → shown in a `FieldViewer` panel (magnitude for vector fields),
  plus the predictive std field. The 16-phase cycle fields animate like Phase 1's limit cycle.

**Sensitivity**
* Variance-based on a fitted scalar surrogate: `sobol(surrogate, None, N, rng, n_boot, names=…)`. Bars S1 / ST with
  bootstrap CIs, per output. N default 4096. Runs in a `ProcessJob`.
* PCE Sobol (analytic, `pce_sobol`) shown next to GP Sobol for comparison, when a PCE is fitted.
* Given-data: `hsic(U, y, n_perm)` (dependence plus p-values; works with any design).
* Morris: if the dataset's design was `MorrisTrajectories`, compute elementary effects from it (`morris` via
  `uqkit.design.morris_effects` / `sensitivity.morris` on the given trajectories). Otherwise offer Morris on the
  surrogate. μ* vs σ plot.
* Field Sobol: `field_sobol(fs.predict_field, N, rng, spec=…, names=…)`. Map of ST (and S1) **per parameter** in the
  field viewer, plus the aggregated indices bar chart.
* Optional (steady, physics-only spaces): active subspace with exact solver gradients (`model.gradient`), as in
  `s6_steady_study.py`.

**Persistence**: "Save analysis" writes `analysis.json` (dataset store path + hash, surrogate configs, seeds, CV
metrics, indices with CIs) and the figures (PNG). "Load analysis" refits from the store and config, then checks the
CV metrics match the saved ones (tolerance 1e-8 relative; mismatch shown).

### 4.3 Phase 2 acceptance tests (all must pass; names are suggestions)
| Test | Criterion |
|---|---|
| `test_study_job_ishigami` | IshigamiModel, Sobol design n = 512, 2 workers, in a StudyJob: 512 rows, all OK, progress events monotone, store resumable (re-run with n = 600 adds exactly 88 rows). |
| `test_study_cancel_no_orphans` | IshigamiModel with `delay=0.2`, cancel mid-run: state `cancelled`, no surviving child or worker processes after 5 s, store readable, rows ≤ n. |
| `test_failures_are_counted` | `FlakyModel(IshigamiModel(), p=0.2)`: dataset failure counts by status equal the model's; analysis uses only OK rows and reports the dropped count. |
| `test_pce_sobol_ishigami` | from the 512-row dataset, PCE degree 8: S1 and ST within 0.03 of `ishigami_exact()`. |
| `test_gp_sobol_ishigami` | GP on 256 Sobol rows + `sobol` N = 4096: ST within 0.06 of exact, exact values inside the 95 % CIs for at least 5 of 6 indices. |
| `test_field_surrogate_cv` | SyntheticFieldModel, 64 rows: field CV Q² ≥ 0.95, energy curve monotone, slider prediction shape = (n_nodes, n_comp). |
| `test_cylinder_campaign_smoke` | steady level0 CylinderModel (`Ubar, nu, tilt`), n = 8, 2 workers: 8 OK rows, `cd` within 5.0–6.5 at Re ≈ 20 points; "open row as single run" gives a `RunConfig` whose run reproduces the row's `cd` to 1e-10. (≤ 60 s; else slow.) |
| `test_campaign_import` | `campaign/design_stability.csv` imports as 128 rows, 7 parameters, scalar `lambda1_re` present, 82 rows with `stable == False`. |
| Qt tests | each new tab builds offscreen; a full Ishigami flow by clicking (configure → run → fit GP → Sobol) ends with indices displayed; regime split creates two surrogates; save and load analysis round-trip. |
| Screenshots | extend `tools/gui_screenshots.py` with Phase 2 views (campaign running, dataset table, CV parity, slice explorer, Sobol bars, field Sobol map) on a real steady level0 campaign (n = 32, about 1 min on 4 cores). Inspect every PNG yourself before committing. |

---

## 5. Phase 3

### 5.1 Tab 5 Calibration

**Problem set-up**
* **Parameters to calibrate**: a subset of the active space (role set to `Role.CALIBRATE`). The others are fixed at
  values the user enters. Priors = the space's distributions (editable).
* **Observations**: choose scalar outputs, plus optional field sensors (points in the domain). Sensors map
  through an `ObservationOperator` on the field (vertex interpolation matrix: `ufe.qoi.point_matrix` on the P1
  space, built in the backend). Data source:
  * *Synthetic*: a "truth" model and θ_true. **Default truth = the next finer mesh level**, solved directly by the
    solver, never by the inversion surrogate. `uqkit.calibrate.is_inverse_crime(truth, inversion)` is evaluated and
    shown in red if true. `synthetic_data(truth, theta_true, noise, rng)` makes the data.
  * *Entered*: values typed in or loaded from a 2-column CSV (`name,value`).
* **Noise**: `NoiseModel.diagonal(sigma)` with σ absolute or relative (% of |y|, floored); optional estimated noise
  scale (`estimate=True`). Full covariance from CSV (stretch).
* **Forward model**: (a) a surrogate from Tab 4 (`ForwardMap(surrogate, space)`), with the toggle
  `surrogate_variance=True` (default on). (b) The solver directly (`ForwardMap(CylinderModel(...), output=...)`):
  steady only, with an evaluation-count estimate and a warning. Exact Jacobians are used automatically when
  `has_analytic_jacobian` (physics-only steady spaces).

**Engines** (in a `ProcessJob`, with progress: stage / iteration / ESS where available):
`laplace`, `map_estimate`, `adaptive_metropolis` (chains ≥ 4), `ensemble_sampler`, `tempered_smc` (default for
surrogate forwards), `eki`, `es_mda`. Defaults as in the reference scripts. Every engine's `Posterior` is summarised
the same way.

**Results**
* Table per parameter: prior, posterior mean, std, 5/50/95 % quantiles, θ_true if synthetic (with in/out of the
  90 % interval).
* Diagnostics: split R̂ (rank-normalised), ESS, acceptance, SMC stages / log-evidence. Thresholds coloured:
  R̂ < 1.01 green, < 1.05 amber, else red; ESS/param ≥ 400 green. **Never assert R̂ on one seed in tests** (§9).
* Corner plot (`widgets.CornerPlot`: 1-D histograms + 2-D scatter/contours, prior box shaded, truth marked).
  MCMC trace plots per chain.
* Posterior predictive: observed values vs predictive mean ± 90 % band (`posterior_predictive`), per observation.
* **Verify with the solver**: run the solver (Phase 1 `RunJob` path) at the posterior mean and at k = 8 posterior
  draws. Show the predicted vs solved outputs. This catches surrogate bias.
* Save: posterior samples (`.npz`), problem config (`.json`), figures.

### 5.2 Tab 6 Robust optimisation

**Problem builder** (maps to `uqkit.robust.RobustProblem`)
* Model: the active `CylinderModel` config (direct solver) or the active surrogate set (surrogate-only exploration).
* **Design variables** x: subset of parameters with design bounds. **Uncertain variables** ξ: the rest of the
  active space, with their law (the space distributions, or a narrower law entered here). Fixed: the others.
* Objective: output, risk measure `Mean`, `MeanStd(κ)`, `CVaR(α)`, `Quantile(α)`, sense min/max.
  Constraints (0..n): output, risk (`Quantile`, `CVaR`, `ExceedProb(threshold)`), operator, bound. Preset example
  (from U6-I): maximise CVaR₀.₉ of `cd` subject to Quantile₀.₉₅(`lambda1_re`) ≤ 0 ("no vortex shedding with 95 %
  probability"), x = (aspect, angle).
* Failure policy (`failure='penalize'` etc., as `RobustProblem` offers), shown with its consequence.
* Uncertainty sample: `UncertainSample.sobol(d_xi, N, seed)` (common random numbers) or `.given(...)`.

**Methods** (in a `ProcessJob`; progress = solver runs used / budget, iteration, current best):
* `saa_solve` with the direct solver (small budgets only; the cost estimate is shown before launch).
* `surrogate_saa(prob, xi, initial=<active dataset or n>, n_iter, batch, max_runs, …)`: default on the cylinder.
  Initial data from the active campaign at no cost, as U6-I does.
* `bayes_opt(prob, xi, max_evals, batch, sampling='crn', …)` with constraints.

**Results**
* 2-D design map (when d_x = 2; else a pair selector with the others at the optimum): objective risk surface and
  P(feasible) from the surrogate, the optimiser path, the nominal-design optimum and the robust optimum.
* Convergence: risk estimate and its band per iteration, design iterate, P(feasible).
* Optimum table: x*, objective risk with a bootstrap band (`evaluate_risk`), constraint margins.
* **Verification by the solver** (button): an independent ξ sample (N = 32–64), solved at x* and at the nominal
  optimum (`ProcessJob` + `LocalPoolExecutor`). Histograms of the objective and constraint outputs at both designs,
  with the risk values. This is the robust-vs-nominal story of U6-I.
* Optional: trade-off sweep over κ or α (`tradeoff_sweep`), Pareto plot.
* Save: problem config (`.json`), training data (`.csv`), results (`.json`), figures.

### 5.3 Phase 3 acceptance tests
| Test | Criterion |
|---|---|
| `test_calib_conjugate_linear` | linear-Gaussian problem (`FunctionTarget` or a linear test model): Laplace mean/cov exact to 1e-6; SMC and AM means within 3 Monte-Carlo standard errors; results identical for the same seed. |
| `test_calib_ishigami_surrogate` | GP on 256 Ishigami rows, synthetic data at θ_true from the *true* model (not the GP), σ = 1 % · range: θ_true inside the 90 % interval for all parameters; `is_inverse_crime` False and shown. |
| `test_calib_diagnostics_robust` | the same problem with AM for seeds 0..4: R̂ < 1.05 for ≥ 4 of 5 seeds (seed-robust criterion, never a single-seed assert). |
| `test_calib_cancel` | a long SMC cancelled: state `cancelled`, no orphan processes. |
| `test_robust_linear_known_answer` | `uqkit.testing.functions_u6.linear_problem` with each risk measure: optimum within 1e-3 of `linear_optimum` / `linear_risk_constant`. |
| `test_robust_chance_constraint` | `chance_problem`: constraint satisfied at the optimum by `evaluate_risk` on an independent sample. |
| `test_robust_cylinder_smoke` (slow) | U6-I style on steady level0 with the joint-campaign design as initial data (or a fresh 32-run campaign): finishes within budget, P(shedding) at x* ≤ 0.05 + band, verification histograms produced. |
| Qt tests | tabs build; synthetic Ishigami calibration by clicks ends with a corner plot and a summary table; robust linear problem by clicks ends with the map and the optimum table; save/load round-trips. |
| Screenshots | calibration corner plot + predictive check on the cylinder (steady, GP from Phase 2); robust design map + verification histograms (cylinder). Inspect every PNG. |

---

## 6. Cross-cutting requirements
* **Performance**: GUI stays responsive (no event-loop stall > 200 ms) during every job. Polling interval 100–1000 ms.
  Plot redraws throttled; big scatter plots use `PathCollection` updates, not full redraws, when live.
* **Errors**: a backend exception in a child shows a dialog with the last traceback line and puts the full
  traceback in the Log dock. The GUI never crashes on bad input. Validate before launch (e.g. `t_avg < T`,
  bounds `a < b`, budgets ≥ initial design).
* **Units and labels**: every axis labelled with the parameter or output name and its unit where known; Re shown
  where it helps (cylinder).
* **Themes**: light and dark must stay legible (Phase 1 `theme.py`). Check one dark screenshot per tab.
* **Docs**: extend `docs/GUI.md` with a section per tab (what it does, which `uqkit` calls, known limits) and
  update the screenshots. README row already points to `docs/GUI.md`.

---

## 7. Work packages and gates
| WP | Content | Gate |
|---|---|---|
| P2.0 | `ProcessJob` (+ `RunJob` on top), `AppState`, `widgets.py` skeleton, orphan-free cancel test | Phase 1 tests green, new job tests green |
| P2.1 | `backend_study.py` + tests (§4.3 rows 1–4, 7–8) | backend tests green |
| P2.2 | Campaign tab + Qt tests | |
| P2.3 | `backend_analysis.py` + tests (§4.3 rows 4–6) | |
| P2.4 | Surrogates and sensitivity tab + Qt tests + screenshots + docs | **Gate P2: stop, report (§10), wait for review** |
| P3.1 | `backend_calib.py` + tests | |
| P3.2 | Calibration tab + Qt tests | |
| P3.3 | `backend_robust.py` + tests | |
| P3.4 | Robust tab + Qt tests + screenshots + docs | **Gate P3: stop, report** |

Commit after every WP with a message that lists tests added and their wall time.

---

## 8. Allowed changes outside `ufe_gui`
1. `ufe.uq.CylinderModel`: public `run_config(theta) -> RunConfig` (wrapping `_config_for`), with a test that the
   run of that config reproduces `evaluate(theta)` scalars.
2. `uqkit.exec.Study.run`: optional `progress: Callable[[int, int], None] | None = None` called after each chunk
   (rows done, n). Only if store polling proves insufficient. Default behaviour unchanged; add a test.
3. Move `_field_cv_q2` (from `benchmarks/s6_steady_study.py`) into `uqkit.validation` only if it is needed by both
   a benchmark and the GUI; otherwise keep a copy in `backend_analysis.py`.
Anything else in `ufe`/`uqkit`: do not change it; report it as a finding (§10).

---

## 9. Pitfalls already met in this project (avoid them)
* **Single-seed MCMC asserts are fragile**: an ensemble-sampler R̂ < 1.05 test failed after a numpy upgrade in
  another build. Use multiple seeds, or a known-answer tolerance in Monte-Carlo standard errors.
* **Silent GUI test skips**: a skipped test is not a pass (use the `UFE_REQUIRE_GUI` guard).
* **Qt in a bare container** needs system libraries (`libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3`) and
  `QT_QPA_PLATFORM=offscreen`.
* **CFL**: on level0 at Re 100, dt = 1e-3 blows up; 5e-4 is the verified value, scaled by 1/Ubar. The solver
  reports `CFL_BLOWUP`; a campaign must show such rows, not drop them silently.
* **`t_avg` must be < `T`** or the run fails with status `OTHER` (validation error). Validate in the form.
* **Regimes**: a parameter box straddling the Hopf point (Re ≈ 49) mixes steady and periodic responses. One global
  surrogate over both is poor, so offer the regime split.
* **Colour scales**: vorticity is dominated by the obstacle boundary layer. Use robust (90th percentile) symmetric
  limits, as Phase 1's `FieldViewer` does.
* **Spawned children re-import `__main__`**: tool scripts and tests must live in files, and job targets must be
  importable top-level functions.
* **BLAS oversubscription**: always `blas_threads=1` in `LocalPoolExecutor`; set `OMP/OPENBLAS/MKL_NUM_THREADS=1` in
  children (Phase 1 does it).
* **pytest output**: the repo's `addopts` already include `-q`; a second `-q` hides the "N passed" line. Do not parse it.

---

## 10. Reporting at each gate
A short markdown report (in the PR description or `docs/GUI_PHASE<N>_REPORT.md`) with:
* what was built (tabs, backend functions), with a screenshot list;
* tests added: names, pass/fail, wall time; the full fast suite result (`pytest` and `pytest uq/tests`) and ruff;
* every acceptance criterion of §4.3 / §5.3 with the measured value;
* changes made outside `ufe_gui` (§8) and why;
* findings: anything in `ufe`/`uqkit` that looked wrong or missing (with a minimal reproduction), not fixed;
* known limits and what was not done.

---

## Appendix A: `uqkit` API cheat sheet (signatures as of this commit)

```text
core      Param(name, dist, role=Role.UNCERTAIN, group=None, unit='', nominal=None)
          ParamSpace(params: tuple[Param, ...])  .names .d .from_unit(U) .to_unit(theta) .sample() .select() .config_hash()
          Uniform(a,b)  Normal(mu,sigma)  LogNormal(mu,sigma)  TruncNormal(mu,sigma,low,high)
          Dataset(space, scalar_names, field_specs, theta, U, scalars, fields, status, cost, ...)
                 .n .valid() .failures() .subset(idx) .split() .save(path) Dataset.load(path)
          DatasetStore(path).load() .n_rows .manifest() .exists()
          Result(scalars, fields, status, cost, meta).ok      Status: OK, CFL_BLOWUP, MESH_FAIL, NO_CONVERGENCE, TIMEOUT, OTHER
          FieldSpec(name, n_nodes, weights, mesh_id, n_comp=1, coords=None, t=None)
exec      Study(model, design, store, seed=0, chunk_size=None, space=None, fixed=None).run(executor, n) -> Dataset
          LocalPoolExecutor(workers=None, blas_threads=1)  (context manager)   SerialExecutor()
design    Sobol(seed, scramble)  LatinHypercube(centered, optimize, n_iter, p)  Halton(seed, scramble)  MonteCarlo()
          MorrisTrajectories(levels=4, delta=None, radial=False)  MaximinAugment()  describe(U) -> dict
reduce    FieldPCA(center=True, method='auto').fit(X, spec, rank=None, energy=None) .encode .decode .energy .cumulative_energy
surrogate GaussianProcess(kernel='matern52'|'matern32'|'rbf', noise_variance=0.0|'learn', mean='constant',
                          shared_kernel=True, n_restarts=3, seed=0, ...) .fit(U,Y) .predict(U, return_std=False, return_cov=False) .sample_paths
          PolynomialChaos(degree=3, basis='legendre'|'hermite'|..., q=1.0, method='ls') .fit .predict .sobol .moments
          FieldSurrogate(reducer, surrogate_factory, rank=None, energy=None) .fit(U, X, spec) .predict_field(U, return_std, include_truncation) .error_budget
validation kfold(factory, U, Y, k=5, seed=0) / loo(...) / holdout(...) -> CVResult.metrics() {q2, nrmse, coverage}
          q2(y, pred)  coverage(y, mu, std, level)  field_errors(X_true, X_pred, spec)
sensitivity sobol(f, d, N, rng, second_order=False, n_boot=200, level=0.95, names=...) -> SobolResult(S1, ST, *_ci)
          pce_sobol(U, Y, degree=5, names=...)  hsic(U, y, n_perm=200, rng, names)  morris(f, d, r, rng, levels=4, ...)
          field_sobol(model_or_fn, N, rng, field=None, spec=..., d=..., names=..., n_boot=..., executor=None)  sobol_from_dataset(ds, output)
          field_sobol_from_dataset(ds, field)  active_subspace(source, ...)
calibrate ForwardMap(source, space=None, output=None, operator=None, fixed=None, jacobian=None)
          ObservationOperator(H)  NoiseModel.diagonal(sigma, estimate=False)  NoiseModel.full(cov, ...)
          LogPosterior(forward, y, noise, surrogate_variance=False)
          laplace(target, ...) map_estimate(...) adaptive_metropolis(target, n_samples, n_chains, ...)
          ensemble_sampler(...) tempered_smc(target, n_particles=1000, ...) eki(lp, ...) es_mda(lp, ...)
          -> Posterior(samples, names, engine, chains, diagnostics) .mean() .cov() .std() .quantile(q) .summary() .ess
          synthetic_data(truth, theta_true, noise, rng, inversion=None)  is_inverse_crime(truth, inversion)
          posterior_predictive(lp, post, n, rng)  split_rhat(chains, rank_normalised)  effective_sample_size(chains)
robust    RobustProblem(model, objective, constraints=(), space=None, design=None, uncertain=None, fixed=None,
                        failure='penalize', ...)
          Objective(output, risk, sense='min')  Constraint(output, risk, op='<=', bound=0.0)
          Mean()  MeanStd(kappa)  CVaR(alpha)  Quantile(alpha)  ExceedProb(threshold)
          UncertainSample.sobol(d, n, seed) / .mc(...) / .given(U, w=None)
          saa_solve(prob, xi, ...)  evaluate_risk(prob, x, xi, level, n_boot)  tradeoff_sweep(prob, xi, kappas|alphas)
          surrogate_risk(prob, x, xi, n_paths)  surrogate_saa(prob, xi, initial, n_iter, batch, max_runs, ...)
          bayes_opt(prob, xi, max_evals, n_init, batch, sampling='crn', ...)
testing   IshigamiModel(a=7, b=0.1, delay=0)  ishigami_exact()  SyntheticFieldModel(n_nodes=150, ...)
          FlakyModel(base, p=0.2, mode='status')  functions_u6: linear_problem, linear_optimum, linear_risk_constant,
          chance_problem, tail_problem, newsvendor_problem, RobustTestModel
ufe.uq    CylinderModel(mode, level, space, scalars, fields, mass, dt, T, t_avg, cycle_phases, require_shedding,
                        stability, out_dir, ...) .evaluate(theta) .gradient(theta) .config()   default_space(mode, include_geometry)
```
Check every signature against the code before use; this appendix is a map, not the contract.

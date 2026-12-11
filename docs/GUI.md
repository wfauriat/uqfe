# `ufe_gui`: desktop GUI for `ufe` and `uqkit` (Phases 1–3)

A PySide6 front end for the owned 2D finite-element flow solver `ufe` and the solver-independent UQ library `uqkit`.
Phase 1 covers a single solver run (**1 Case**, **2 Run and fields**). Phase 2 adds **3 Campaign** and
**4 Surrogates and sensitivity**. Phase 3 adds **5 Calibration** and **6 Robust optimisation**.

The GUI adds **no numerical method**: every number comes from `ufe` or `uqkit`, invoked through Qt-free backend modules.

## Install and launch

```bash
uv sync --extra gui            # adds PySide6; ufe and uqkit do not depend on it
uv run ufe-gui                 # or: uv run python -m ufe_gui
uv run ufe-gui runs/gui/dfg2d2_level0.npz      # open a saved run (or a case .json) directly
uv run ufe-gui --theme dark
```

On a bare Linux machine, Qt also needs a few system libraries (Ubuntu: `libegl1 libgl1 libxkbcommon0
libfontconfig1 libdbus-1-3`).

## What it does

| Tab | Content |
|---|---|
| **1 Case** | Presets (DFG 2D-1 steady, DFG 2D-2 von Kármán). Mesh level and curved or straight obstacle cells. Geometry: centre, area-equivalent radius, ellipse aspect and angle, channel size. Physics: ν, Ubar, inflow tilt, ramp. Solver: IPCS (dt with a *Suggest* button, T, phase-invariant statistics window, limit-cycle phases, snapshots) or steady Newton (leading eigenvalues, exact sensitivities). Live derived quantities: Re, regime hint, number of steps, run identity (config hash), and a warning when a value leaves the verified range. Mesh preview with morphing quality report (`MESH_FAIL` as data). |
| **2 Run and fields** | Run and Stop, progress with ETA, live C_D, C_L and Δp history. Summary table and failure status (`CFL_BLOWUP`, `MESH_FAIL`, `NO_CONVERGENCE`, ...). Field viewer: steady \|u\| with streamlines, pressure, vorticity, eigenmodes; unsteady mean/RMS, harmonics, animated limit cycle and raw snapshots. |
| **3 Campaign** | Configure a `CylinderModel` (steady/unsteady, mesh level, stability eigenvalues, unsteady `T`/`t_avg`/`dt`, scalar/field outputs) or a solver-free test model (`IshigamiModel`, `SyntheticFieldModel`, optionally wrapped in `FlakyModel`). Edit the parameter space in physical units (`Uniform`, `Normal`, `LogNormal`, `TruncNormal`; inactive rows become fixed values), check geometry box corners for `MESH_FAIL` and Hopf-straddling Re ranges, preview designs (`Sobol`, `LatinHypercube`, `Halton`, `MonteCarlo`, `MorrisTrajectories`) with `uqkit.design.describe` metrics, estimate cost (table or nominal pilot run), run a resumable `Study` in a spawned child process with `LocalPoolExecutor`, inspect finished points in a virtual `QTableView` (filter by status, export CSV, import `campaign/design_stability.csv`), and open any row in Tab 1 as a single run. **Regime pair** page: one shared box, a steady campaign with linear stability, then an unsteady campaign only at points the steady one predicts to shed (see below). |
| **4 Surrogates and sensitivity** | Fit scalar surrogates (`GaussianProcess`, `PolynomialChaos`) with `kfold` or `loo` CV, traffic-light Q² table, parity plot with ±2σ bars by fold, and optional regime splitting (e.g. `stable` vs `unstable`). Interactive 20 Hz **Slice explorer** in physical units with training-band overlay. Fit POD + GP `FieldSurrogate` with cumulative energy curve, W-norm k-fold CV, `error_budget()` (truncation vs regression), and live predicted field + std viewer (with cycle animation). Global sensitivity: GP `sobol` (with bootstrap CIs), analytic `pce_sobol` side-by-side, given-data `hsic`, `morris` (on dataset trajectories or surrogate), and `field_sobol` per-parameter spatial maps + aggregated indices. Reproducible pickle-free JSON save/load that refits and verifies CV metrics (1e-8 relative tolerance). |
| **5 Calibration** | Bayesian inverse problem on a Tab 4 surrogate (with optional GP predictive variance `sigma²` in the likelihood) or a direct solver / test model (`LinearTestModel`, `IshigamiModel`, `CylinderModel` scalar or P1 field sensors). Split parameters into calibrated vs fixed; supply observed data, CSV, or non-inverse-crime synthetic data (finer mesh / true model, with an explicit orange warning badge when the same surrogate generates and fits data). Run any of 7 `uqkit.calibrate` engines (`tempered_smc`, `adaptive_metropolis`, `ensemble_sampler`, `laplace`, `map_estimate`, `eki`, `es_mda`) in a spawned `ProcessJob`. Inspect posterior summary (mean, std, q05/q50/q95, rank-normalised split R-hat, ESS, truth-in-CI), corner plot, multi-chain trace plots, posterior predictive check, and direct-solver verification at the posterior mean + draws. Save/load `calibration.json` + `posterior.npz`. |
| **6 Robust optimisation** | Robust design under uncertainty over design variables `x` and uncertain parameters `ξ` (with built-in **U6-I** cylinder preset and solver-free test presets). Configure objective risk (`Mean`, `MeanStd`, `CVaR`, `Quantile`, `ExceedProb`) and chance/risk constraints (`Constraint(output, risk, op, bound)`) via `uqkit.robust.RobustProblem`. Solve with `surrogate_saa` (default on surrogates), `saa_solve`, or `bayes_opt` in a spawned `ProcessJob`. Inspect optimum table, convergence history, 2-D design map (`x₁ × x₂` risk contour + feasible boundary + trajectory), robust vs nominal comparison with out-of-sample `evaluate_risk` MC/solver checks, and push `x*` directly to Tab 1. Save/load `robust.json` + `trace.csv`. |
| **8 NACA / SA** | Self-contained NACA 4-digit airfoil case definition, mesh preview, steady laminar / steady Spalart–Allmaras (`SA-neg`) RANS / unsteady IPCS runner, and flow-field visualiser. Presets (`naca0012-steady`, `naca0012-sa`, `naca0012-stall`), geometry controls (AoA, thickness, camber, camber position, chord, pivot, channel size), mesh morphing preview with quality metrics, turbulence closure (`none` / `sa_neg`, `chi_inf`, SUPG, editable SA constants `cb1`/`cv1`/`kappa`/`sigma`), and interactive field viewer (`|u|`, `pressure`, `vorticity`, `nu_t / nu`, streamlines, mesh overlay, zoom regions, animated unsteady snapshots, and live $C_L$/$C_D$ history). |
| File menu | Open or save a case (`.json`, `RunConfig`), open or save a run (`.npz`, `RunBundle`). Default folder: `runs/gui/`. Airfoil cases/runs route automatically to Tab 8. |

### Tab 3 — Campaign

* **`uqkit` / `ufe` calls**: `ufe.uq.CylinderModel` (`default_space`, `run_config`), `uqkit.core` (`ParamSpace`,
  `Dataset`, `DatasetStore`, `Status`), `uqkit.design` (`Sobol`, `LatinHypercube`, `Halton`, `MonteCarlo`,
  `MorrisTrajectories`, `describe`), `uqkit.exec` (`Study`, `LocalPoolExecutor`, `SerialExecutor`), `uqkit.testing`
  (`IshigamiModel`, `SyntheticFieldModel`, `FlakyModel`).
* **Resumability & cancellation**: runs execute inside a spawned `ProcessJob` (`os.setsid()` + `SIGTERM`/`SIGKILL`
  process-group teardown). Cancelling terminates all pool workers cleanly with at most one chunk lost; re-running
  against the same store continues from the last committed chunk. Config mismatches list differing keys and never
  overwrite the store.
* **Progress**: reported after every finished run (`Study.run(..., progress_per_run=True)`; the pool collects results
  as they complete), while rows are still written to the store, and the table / scatter refreshed, once per chunk.
  Until the first run finishes the bar is busy (indeterminate); a resumed campaign starts at the stored fraction and its
  ETA counts only the runs computed in the current session.
* **Known limits**: `campaign/design_stability.csv` imports as a scalar-only dataset unless per-run `fields.npz`
  directories exist on disk.

![Campaign running](gui/9_campaign_running.png)
![Campaign dataset table](gui/10_campaign_dataset.png)

### Tab 4 — Surrogates and sensitivity

* **`uqkit` calls**: `uqkit.surrogate` (`GaussianProcess`, `PolynomialChaos`, `FieldSurrogate`), `uqkit.reduce`
  (`FieldPCA`), `uqkit.validation` (`kfold`, `loo`), `uqkit.sensitivity` (`sobol`, `pce_sobol`, `hsic`, `morris`,
  `field_sobol`), `uqkit.design.morris_effects`.
* **Failures are data**: non-OK rows are excluded from every fit and sensitivity run, and the dropped count and
  per-status breakdown are displayed on screen and saved in `analysis.json`.
* **Known limits**: active subspace with exact `model.gradient` is not yet exposed in Tab 4; large `n` HSIC is
  O(n²) as in `uqkit`.

![Surrogate CV and parity](gui/12_surrogate_cv_parity.png)
![Slice explorer](gui/13_surrogate_slices.png)
![Sobol sensitivity](gui/14_sensitivity_sobol.png)
![Field Sobol map](gui/15_sensitivity_field_sobol.png)

### Tab 5 — Calibration

* **`uqkit` calls**: `uqkit.calibrate` (`ForwardMap`, `ObservationOperator`, `NoiseModel`, `LogPosterior`, `Posterior`,
  `tempered_smc`, `adaptive_metropolis`, `ensemble_sampler`, `laplace`, `map_estimate`, `eki`, `es_mda`,
  `synthetic_data`, `is_inverse_crime`, `posterior_predictive`, `split_rhat`, `effective_sample_size`), plus
  `ufe.qoi.point_matrix` for P1 field sensor interpolation.
* **Anti-inverse-crime & surrogate variance**: synthetic observations default to a finer mesh (`level1`) or the true
  model rather than the surrogate being calibrated; if the same surrogate is used, an explicit inverse-crime warning
  banner is shown. GP predictive variance (`sigma²`) is included in the likelihood by default.
* **Known limits**: `laplace` and `map_estimate` use finite-difference or analytic gradients and assume a unimodal
  posterior; `ensemble_sampler` requires `n_walkers >= 2 * d`.

![Calibration corner plot](gui/17_calib_corner.png)
![Calibration posterior predictive check](gui/18_calib_ppc.png)

### Tab 6 — Robust optimisation

* **`uqkit` calls**: `uqkit.robust` (`RobustProblem`, `Objective`, `Constraint`, `Mean`, `MeanStd`, `CVaR`, `Quantile`,
  `ExceedProb`, `UncertainSample`, `saa_solve`, `surrogate_saa`, `bayes_opt`, `evaluate_risk`).
* **Preset & verification**: includes the **U6-I** cylinder preset (maximise `CVaR₀.₉(cd)` over `(aspect, angle)`
  subject to `Q₀.₉₅(lambda1_re) ≤ 0` under uncertain `(Ubar, nu, tilt, R, cy)`, seeded from
  `campaign/design_stability.csv`), compares the robust optimum against the nominal optimum evaluated at `E[ξ]`, and
  verifies both with independent out-of-sample MC or direct solver evaluations.
* **Known limits**: the 2-D design map is rendered when the problem has at least two design variables (fixing any
  additional design variables at `x*`).

![Robust optimisation design map](gui/20_robust_design_map.png)
![Robust vs nominal verification](gui/21_robust_verify.png)

### Tab 7 — Workbench

Optimisation "by hand": move the design values and watch fields and QoIs respond through surrogates of one campaign.

* **Data**: the campaign loaded in Tabs 3/4, or a store from `runs/gui_studies` opened from the tab. *Build
  surrogates* fits one GP per scalar and one POD+GP per field with the Tab 4 functions, in a child process.
* **Views**: prediction, GP std, difference to a pinned design, difference to the nearest run; below it the stored
  solver field of the nearest successful run; cycle fields are animated. Geometry is drawn on the true morphed mesh.
* **QoIs and map**: prediction, ±2σ, change from the pinned design, nearest-run value and CV Q²; the 2-D map shades
  one predicted QoI over any two parameters (click a run to jump to it, drag to move the design point).
* **Regime pair**: choose under *pair with* a pair made in Tab 3 (listed first, marked ⇄), or a store of the other
  mode over the same parameter box, fixed values and mesh level (the steady one needs "stability eigvals" >= 1). A pair
  can also be opened directly from the campaign selector (⇄ entries): its steady store is loaded and the pair
  selected. A GP on `lambda1_re` gives P(unsteady) and the critical Re, switches between the surrogate sets (auto /
  forced), and draws the onset line on the design map. The steady set trains on linearly stable points only, the
  unsteady set on shedding runs with saturated lift (`|cl_growth - 1| <= 0.05`). A warning is shown within 15 % of the
  critical Re. Matching quantities carry over across the switch (`cd` / `cd_mean`, `|vel|` / `|vel_mean|`, ...).
  Regimes are keyed by the member's mode (`steady` / `unsteady`), or by member id when two members share a mode; with
  more than two members only the base regime and the "shed" regime are chosen automatically, the others by the radio
  buttons.

![Workbench on a regime pair](gui/24_workbench_pair.png)

*Toy onset model (solver-free, `tools/gui_screenshots.py --phase pair`): the pictures show the pair machinery, not flow
results.*

### Regime pairs (Tab 3, page "Regime pair")

A pair is a directory `runs/gui_pairs/<name>/` with `pair.json` and two ordinary campaign stores under `members/`
(`base`: steady with stability, `shed`: unsteady). One box is shared by both, because the per-mode defaults of
Tab 3 do not overlap in `Ubar` and could never pair.

1. **Steady campaign** (Sobol, `stability >= 1`) over the shared box.
2. **Plan**: a GP on `lambda1_re` gives P(shed) at 4096 candidate points; those with P >= `p_min` (default 0.30, so the
   transition is sampled) are thinned to the requested number by greedy maximin and saved as `pool_U.npy`.
   The plan is refused when fewer than 8 steady runs lie on either side of onset (box does not straddle it).
3. **Unsteady campaign** on exactly those points.

Every phase is resumable: Stop keeps the finished runs and running the same set-up again continues. The pool is
re-planned until the unsteady campaign has its first rows and is then frozen. The panel shows, before launch, the
Reynolds range of the box and the share of the `Ubar` range above Re 48.7 (DFG circle): the default box is about two
thirds above onset, so give the steady campaign enough runs (64 by default) to put at least 8 on the stable side.
*Existing pairs* summarises members, onset check and invariant errors and opens either store; *Adopt* builds a pair
from two existing stores (same space, fixed values and mesh) and never overwrites an existing pair.
Stores carry their configuration (`gui_study_config`) from the moment they are created, so an interrupted campaign is
still recognised.

![Regime pair page](gui/23_pair_panel.png)

* **Known limits**: without a pair there is no switch; sliders stay inside the design ranges; differences are node by
  node on morphed meshes; Tab 1 rounds the values received through *Send to solver*.

More screenshots (including Phase 1 and dark-theme checks) live in [`docs/gui/`](gui/). To regenerate them:

```bash
QT_QPA_PLATFORM=offscreen uv run python tools/gui_screenshots.py --out docs/gui --phase all
```

## Design

```
src/ufe_gui/
├── backend.py            Qt-free; RunConfig, mesh preview, ProcessJob & RunJob (spawn, orphan-free cancel), RunBundle
├── backend_study.py      Qt-free; model factory, ParamSpace editing, design catalogue, StudyJob, PilotJob, dataset I/O
├── backend_analysis.py   Qt-free; GP/PCE & FieldSurrogate fits, CV, slices, Sobol/PCE/HSIC/Morris/FieldSobol, JSON I/O
├── backend_calib.py      Qt-free; ForwardMap, NoiseModel, 7 inference engines, PPC, solver verify, JSON+NPZ I/O
├── backend_robust.py     Qt-free; RobustProblem, risk measures, SAA/surrogate_saa/BO, U6-I preset, verify, JSON+CSV I/O
├── backend_workbench.py  Qt-free; all-output fits, point prediction, nearest run, numba field rasteriser, PairContext
├── backend_pair.py       Qt-free; regime pair manifest and invariants, PoolDesign, onset guard, adaptive plan, PairJob
├── state.py              AppState(QObject): session state shared across tabs
├── widgets.py            Shared widgets: ProgressStrip, ResultTable, ParamTable, SliderPanel, CornerPlot
├── case_tab.py           Tab 1: form <-> RunConfig, mesh preview in QThread
├── run_tab.py            Tab 2: run control, live forces, summary, FieldViewer
├── campaign_tab.py       Tab 3: campaign builder, StudyJob runner, QTableView dataset browser
├── surrogate_tab.py      Tab 4: surrogates, CV parity, slice explorer, FieldMapPanel, sensitivity
├── calib_tab.py          Tab 5: Bayesian calibration, corner/trace/PPC plots, direct-solver verification
├── robust_tab.py         Tab 6: robust optimisation, 2-D design map, convergence, robust-vs-nominal verify
├── pair_panel.py         Tab 3 page "Regime pair": create, run, inspect and adopt pairs
├── workbench_tab.py      Tab 7: sliders, predicted vs nearest-run fields, QoI table, design map, regime switch
├── workbench_widgets.py  Painted FieldCanvas and DesignMap
├── canvas.py             Matplotlib canvas + toolbar following the theme
├── theme.py              Light / dark Fusion palettes (auto-detected)
└── app.py                MainWindow, menus, log dock, `ufe-gui` entry point
```

* **Layering**: only `backend*.py` modules import `ufe` or `uqkit`; tab modules and `widgets.py`/`state.py` never do,
  and backend modules never import `PySide6`.
* **Nothing slow on the GUI thread**: solver runs, campaigns, pilot runs, surrogate fits + CV, sensitivity runs,
  Bayesian calibration, solver verification, and robust optimisation all execute in spawned child processes via
  `ProcessJob` with progress and hard orphan-free cancel.
* **Reproducible, pickle-free persistence**: `RunBundle` uses compressed `.npz` + JSON; campaigns use `DatasetStore`;
  Tab 4 saves `analysis.json` (store path, hashes, configs, seeds, CV metrics, sensitivity indices) and refits + checks
  CV metrics to 1e-8 relative tolerance on load; Tab 5 saves `calibration.json` + `posterior.npz`; Tab 6 saves
  `robust.json` + `trace.csv`.

## Tests

* `tests/test_gui_backend.py` (Qt-free): Phase 1 presets, mesh preview, `RunJob`, `RunBundle`.
* `tests/test_gui_process_job.py` (Qt-free + offscreen Qt): `ProcessJob` progress/error/crash/orphan-free cancel,
  `AppState`, shared widgets.
* `tests/test_gui_study_backend.py` (Qt-free): `StudyJob` Ishigami resumability, orphan-free cancel, `FlakyModel`
  failure accounting, `campaign/design_stability.csv` import, `CylinderModel.run_config`, `Study.run` progress hook,
  and `@pytest.mark.slow` steady cylinder campaign smoke test.
* `tests/test_gui_analysis_backend.py` (Qt-free): PCE & GP Sobol against `ishigami_exact()`, `FieldSurrogate` CV Q²,
  HSIC, Morris, regime split, multi-output scale-disparity CV consistency, JSON save/load verification.
* `tests/test_gui_calib_backend.py` (Qt-free): conjugate linear-Gaussian posterior check, Ishigami GP calibration
  (non-inverse-crime), multi-chain R-hat/ESS/PPC/JSON+NPZ I/O, `CalibrationJob` orphan-free cancel.
* `tests/test_gui_robust_backend.py` (Qt-free): linear-quadratic known-answer `MeanStd`, chance-constraint feasibility
  and `verify()` check + JSON/CSV I/O, `RobustJob` orphan-free cancel, and `@pytest.mark.slow` steady cylinder robust
  optimisation smoke test.
* `tests/test_gui_app.py`, `tests/test_gui_campaign_tab.py`, `tests/test_gui_surrogate_tab.py`,
  `tests/test_gui_calib_tab.py`, `tests/test_gui_robust_tab.py` (offscreen Qt): skipped with reason when PySide6 / Qt
  libs are absent; `UFE_REQUIRE_GUI=1` turns skips into failures.

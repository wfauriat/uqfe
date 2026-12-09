# `ufe_gui`: desktop GUI for `ufe` and `uqkit` (Phases 1–2)

A PySide6 front end for the owned 2D finite-element flow solver `ufe` and the solver-independent UQ library `uqkit`.
Phase 1 covers a single solver run (**1 Case**, **2 Run and fields**). Phase 2 adds **3 Campaign** and
**4 Surrogates and sensitivity**. Phase 3 (calibration, robust optimisation) comes next.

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
| **3 Campaign** | Configure a `CylinderModel` (steady/unsteady, mesh level, stability eigenvalues, unsteady `T`/`t_avg`/`dt`, scalar/field outputs) or a solver-free test model (`IshigamiModel`, `SyntheticFieldModel`, optionally wrapped in `FlakyModel`). Edit the parameter space in physical units (`Uniform`, `Normal`, `LogNormal`, `TruncNormal`; inactive rows become fixed values), check geometry box corners for `MESH_FAIL` and Hopf-straddling Re ranges, preview designs (`Sobol`, `LatinHypercube`, `Halton`, `MonteCarlo`, `MorrisTrajectories`) with `uqkit.design.describe` metrics, estimate cost (table or nominal pilot run), run a resumable `Study` in a spawned child process with `LocalPoolExecutor`, inspect finished points in a virtual `QTableView` (filter by status, export CSV, import `campaign/design_stability.csv`), and open any row in Tab 1 as a single run. |
| **4 Surrogates and sensitivity** | Fit scalar surrogates (`GaussianProcess`, `PolynomialChaos`) with `kfold` or `loo` CV, traffic-light Q² table, parity plot with ±2σ bars by fold, and optional regime splitting (e.g. `stable` vs `unstable`). Interactive 20 Hz **Slice explorer** in physical units with training-band overlay. Fit POD + GP `FieldSurrogate` with cumulative energy curve, W-norm k-fold CV, `error_budget()` (truncation vs regression), and live predicted field + std viewer (with cycle animation). Global sensitivity: GP `sobol` (with bootstrap CIs), analytic `pce_sobol` side-by-side, given-data `hsic`, `morris` (on dataset trajectories or surrogate), and `field_sobol` per-parameter spatial maps + aggregated indices. Reproducible pickle-free JSON save/load that refits and verifies CV metrics (1e-8 relative tolerance). |
| File menu | Open or save a case (`.json`, `RunConfig`), open or save a run (`.npz`, `RunBundle`). Default folder: `runs/gui/`. |

### Tab 3 — Campaign

* **`uqkit` / `ufe` calls**: `ufe.uq.CylinderModel` (`default_space`, `run_config`), `uqkit.core` (`ParamSpace`,
  `Dataset`, `DatasetStore`, `Status`), `uqkit.design` (`Sobol`, `LatinHypercube`, `Halton`, `MonteCarlo`,
  `MorrisTrajectories`, `describe`), `uqkit.exec` (`Study`, `LocalPoolExecutor`, `SerialExecutor`), `uqkit.testing`
  (`IshigamiModel`, `SyntheticFieldModel`, `FlakyModel`).
* **Resumability & cancellation**: runs execute inside a spawned `ProcessJob` (`os.setsid()` + `SIGTERM`/`SIGKILL`
  process-group teardown). Cancelling terminates all pool workers cleanly with at most one chunk lost; re-running
  against the same store continues from the last committed chunk. Config mismatches list differing keys and never
  overwrite the store.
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
├── state.py              AppState(QObject): session state shared across tabs
├── widgets.py            Shared widgets: ProgressStrip, ResultTable, ParamTable, SliderPanel, CornerPlot
├── case_tab.py           Tab 1: form <-> RunConfig, mesh preview in QThread
├── run_tab.py            Tab 2: run control, live forces, summary, FieldViewer
├── campaign_tab.py       Tab 3: campaign builder, StudyJob runner, QTableView dataset browser
├── surrogate_tab.py      Tab 4: surrogates, CV parity, slice explorer, FieldMapPanel, sensitivity
├── canvas.py             Matplotlib canvas + toolbar following the theme
├── theme.py              Light / dark Fusion palettes (auto-detected)
└── app.py                MainWindow, menus, log dock, `ufe-gui` entry point
```

* **Layering**: only `backend*.py` modules import `ufe` or `uqkit`; tab modules and `widgets.py`/`state.py` never do,
  and backend modules never import `PySide6`.
* **Nothing slow on the GUI thread**: solver runs, campaigns, pilot runs, surrogate fits + CV, and sensitivity runs all
  execute in spawned child processes via `ProcessJob` with progress and hard orphan-free cancel.
* **Reproducible, pickle-free persistence**: `RunBundle` uses compressed `.npz` + JSON; campaigns use `DatasetStore`;
  Tab 4 saves `analysis.json` (store path, hashes, configs, seeds, CV metrics, sensitivity indices) and refits + checks
  CV metrics to 1e-8 relative tolerance on load.

## Tests

* `tests/test_gui_backend.py` (Qt-free): Phase 1 presets, mesh preview, `RunJob`, `RunBundle`.
* `tests/test_gui_process_job.py` (Qt-free + offscreen Qt): `ProcessJob` progress/error/crash/orphan-free cancel,
  `AppState`, shared widgets.
* `tests/test_gui_study_backend.py` (Qt-free): `StudyJob` Ishigami resumability, orphan-free cancel, `FlakyModel`
  failure accounting, `campaign/design_stability.csv` import, `CylinderModel.run_config`, `Study.run` progress hook,
  and `@pytest.mark.slow` steady cylinder campaign smoke test.
* `tests/test_gui_analysis_backend.py` (Qt-free): PCE & GP Sobol against `ishigami_exact()`, `FieldSurrogate` CV Q²,
  HSIC, Morris, regime split, JSON save/load verification.
* `tests/test_gui_app.py`, `tests/test_gui_campaign_tab.py`, `tests/test_gui_surrogate_tab.py` (offscreen Qt):
  skipped with reason when PySide6 / Qt libs are absent; `UFE_REQUIRE_GUI=1` turns skips into failures.

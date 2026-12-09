# `ufe_gui` Phase 2 Gate Report (P2.0–P2.4)

Branch: `claude/confident-volta-5ryujn`  
Spec: `docs/specs/GUI_PHASE2_3_SPEC.md` (Gate P2)

---

## 1. What was built

### Architecture & shared modules (P2.0, commit `57030ae`)
* `src/ufe_gui/backend.py`: generalised `RunJob` into `ProcessJob(target, payload)` (spawned child with `os.setsid()`,
  `SIGTERM` -> `SystemExit`, and `SIGTERM`/`SIGKILL` process-group teardown for orphan-free cancellation;
  `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1`). Re-expressed `RunJob` on top of `ProcessJob` keeping its Phase 1 API.
* `src/ufe_gui/state.py`: `AppState(QObject)` owned by `MainWindow` (active `ParamSpace`, `Dataset`, store path,
  model config, fitted surrogates, results; signals `space_changed`, `dataset_changed`, `surrogates_changed`,
  `result_ready`, `open_single_run`).
* `src/ufe_gui/widgets.py`: shared Qt-only widgets (`ProgressStrip`, `ResultTable`, `ParamTable`, `SliderPanel`,
  `CornerPlot`).

### Tab 3 — Campaign (P2.1 `e787c65`, P2.2 `ba8997d`)
* `src/ufe_gui/backend_study.py` (Qt-free): model factory (`CylinderModel` steady/unsteady, `IshigamiModel`,
  `SyntheticFieldModel`, `FlakyModel` wrapper), `ParamTable <-> ParamSpace + fixed`, geometry corner mesh validation
  & Hopf-straddling Re range check, design catalogue (`Sobol`, `LatinHypercube`, `Halton`, `MonteCarlo`,
  `MorrisTrajectories`) with `uqkit.design.describe` metrics, cost estimate, `PilotJob`, `StudyJob` (resumable
  `uqkit.exec.Study` + `LocalPoolExecutor(blas_threads=1)` with orphan-free cancel and config-mismatch diff),
  `DatasetStore` loader, CSV export, `campaign/design_stability.csv` importer, and `row_to_run_config`.
* `src/ufe_gui/campaign_tab.py`: Tab 3 wired into `MainWindow` via `AppState`, virtual `QTableView` (`DatasetTableModel`)
  with status filter, design preview, live scatter, and "Open row as single run".

### Tab 4 — Surrogates and sensitivity (P2.3 `a8cda00`, P2.4)
* `src/ufe_gui/backend_analysis.py` (Qt-free): `GaussianProcess` and `PolynomialChaos` scalar surrogates with `kfold` /
  `loo` CV, traffic-light Q² metrics, fast in-process slice predictions, POD + GP `FieldSurrogate` with W-norm k-fold CV
  and `error_budget()`, regime splitting (`split_dataset_by_regime`), `sobol` (GP), `pce_sobol`, `hsic`, `morris`
  (dataset trajectories or surrogate), `field_sobol` (per-parameter maps + aggregated indices), picklable `_ScalarFactory`,
  and pickle-free JSON save/load with CV refit verification (`1e-8` relative tolerance).
* `src/ufe_gui/surrogate_tab.py`: Tab 4 wired into `MainWindow` via `AppState`, CV table + parity plot (±2σ by fold),
  20 Hz `SliderPanel` slice explorer, POD energy curve + `FieldMapPanel` (static & animated fields), Sobol/HSIC/Morris/Field
  Sobol views, regime-split fitting, and JSON save/load.

### Documentation & screenshots (P2.4)
* `docs/GUI.md`: extended with Tab 3 and Tab 4 sections, `uqkit` call maps, known limits, and screenshots.
* `tools/gui_screenshots.py`: extended with `--phase {1,2,all}` and `capture_phase2()` on a real 32-run steady `level0`
  `CylinderModel` campaign (`runs/gui_studies/screenshots_steady_32`). All 8 PNGs were generated and visually inspected:
  * `docs/gui/9_campaign_running.png`
  * `docs/gui/10_campaign_dataset.png`
  * `docs/gui/11_campaign_dark.png` (dark theme check, Tab 3)
  * `docs/gui/12_surrogate_cv_parity.png`
  * `docs/gui/13_surrogate_slices.png`
  * `docs/gui/14_sensitivity_sobol.png`
  * `docs/gui/15_sensitivity_field_sobol.png`
  * `docs/gui/16_surrogate_dark.png` (dark theme check, Tab 4)

---

## 2. Test results & durations

### New Phase 2 fast tests (21 passed in 60.63 s ≤ 120 s budget)
Command:
```bash
UFE_REQUIRE_GUI=1 QT_QPA_PLATFORM=offscreen uv run pytest \
  tests/test_gui_process_job.py tests/test_gui_study_backend.py \
  tests/test_gui_campaign_tab.py tests/test_gui_analysis_backend.py \
  tests/test_gui_surrogate_tab.py --durations=15
```
Result: **21 passed, 1 deselected (`@pytest.mark.slow`) in 60.63 s**.

Slowest 15 durations:
```text
12.57s call     tests/test_gui_study_backend.py::test_cylinder_model_run_config_reproduces_evaluate
 8.04s call     tests/test_gui_surrogate_tab.py::test_ishigami_click_flow_gp_sobol_and_save_load
 7.27s call     tests/test_gui_analysis_backend.py::test_gp_sobol_ishigami
 6.01s call     tests/test_gui_study_backend.py::test_study_job_ishigami
 5.15s call     tests/test_gui_surrogate_tab.py::test_regime_split_creates_two_surrogates
 3.05s call     tests/test_gui_study_backend.py::test_failures_are_counted
 2.07s call     tests/test_gui_analysis_backend.py::test_fit_scalar_job_in_child_process
 1.93s call     tests/test_gui_process_job.py::test_process_job_cancel_no_orphans
 1.91s call     tests/test_gui_process_job.py::test_process_job_crash_reported
 1.90s call     tests/test_gui_campaign_tab.py::test_campaign_tab_ishigami_flow
 1.84s call     tests/test_gui_study_backend.py::test_design_preview_corners_cost_pilot_and_csv
 1.73s call     tests/test_gui_study_backend.py::test_study_cancel_no_orphans
 1.09s call     tests/test_gui_process_job.py::test_process_job_success_and_progress
 1.03s call     tests/test_gui_process_job.py::test_process_job_error_keeps_traceback
 0.80s call     tests/test_gui_campaign_tab.py::test_campaign_tab_import_csv_and_open_row
```

### Phase 2 slow test
* `uv run pytest -m slow tests/test_gui_study_backend.py` (`test_cylinder_campaign_smoke`): **1 passed in 39.32 s**.

### Full suites & lint
* `UFE_REQUIRE_GUI=1 QT_QPA_PLATFORM=offscreen uv run pytest`: **107 passed, 22 deselected in 392.65 s (0:06:32)**.
* `uv run pytest uq/tests`: **308 passed in 212.35 s (0:03:32)**.
* `uv run ruff check src tests`: **All checks passed!**

---

## 3. §4.3 Acceptance criteria

| Criterion | Test / Verification | Measured Result |
|---|---|---|
| `test_study_job_ishigami` | `tests/test_gui_study_backend.py::test_study_job_ishigami` | 512/512 OK, progress monotone (`64..512`), resume to 600 adds 88 rows; config mismatch lists `seed`. |
| `test_study_cancel_no_orphans` | `tests/test_gui_study_backend.py::test_study_cancel_no_orphans` | State `cancelled`, 0 surviving child/worker PIDs within 5 s, store readable with ≤ 64 rows. |
| `test_failures_are_counted` | `tests/test_gui_study_backend.py::test_failures_are_counted` & `test_flaky_analysis_*` | `CFL_BLOWUP` count matches `FlakyModel.fails()` exactly; analysis drops non-OK rows and reports `n_used`/`n_dropped`/`failures`. |
| `test_pce_sobol_ishigami` | `tests/test_gui_analysis_backend.py::test_pce_sobol_ishigami` | 512 rows, PCE degree 8: `S1` and `ST` within `0.03` of `ishigami_exact()`. |
| `test_gp_sobol_ishigami` | `tests/test_gui_analysis_backend.py::test_gp_sobol_ishigami` | GP on 256 Sobol rows + `sobol` N=4096: `ST` within `0.06` of exact, ≥ 5/6 exact indices inside 95% CIs. |
| `test_field_surrogate_cv` | `tests/test_gui_analysis_backend.py::test_field_surrogate_cv` | `SyntheticFieldModel` (64 rows, RBF, `energy=0.999`): CV Q² = `0.9501 ≥ 0.95`, energy curve monotone, prediction shape `(120, 1)`. |
| `test_cylinder_campaign_smoke` | `tests/test_gui_study_backend.py::test_cylinder_campaign_smoke` (`@pytest.mark.slow`) | 8/8 OK steady `level0` runs, `cd` reproduces via `row_to_run_config` to `< 1e-10` (39.32 s on 2 cores). |
| `test_campaign_import` | `tests/test_gui_study_backend.py::test_campaign_import` | `campaign/design_stability.csv`: 128 rows, 7 params, `lambda1_re` present, 82 rows with `stable == False`. |
| Qt tests | `tests/test_gui_campaign_tab.py`, `tests/test_gui_surrogate_tab.py` | Both tabs build offscreen; Ishigami click flow (configure -> run -> fit GP -> Sobol) displays indices; regime split creates `gp [stable]` and `gp [unstable]`; JSON save/load round-trip verified (`< 1e-8` rel). |
| Screenshots | `tools/gui_screenshots.py --phase 2` | 8 PNGs on real 32-run steady `level0` campaign (CV Q² = `0.9965`–`1.0000`, vel field CV Q² = `0.9999`, vel `ST[Ubar] = 0.984`), light & dark themes visually inspected. |

---

## 4. Changes outside `ufe_gui` (§8)

1. `src/ufe/uq.py`: added public `CylinderModel.run_config(theta) -> RunConfig` wrapping `_config_for`, tested by
   `test_cylinder_model_run_config_reproduces_evaluate` (reproduces `evaluate(theta)` scalars to `1e-12`).
2. `uq/uqkit/exec/study.py`: added optional `progress=None` callback to `Study.run` called as `progress(hi, n)` after
   each chunk is appended, tested by `test_study_run_progress_callback`. Default behaviour unchanged; all 308 `uq/tests`
   pass.
3. `_field_cv_q2`: kept in `src/ufe_gui/backend_analysis.py` as `field_cv_q2` (no change to `uqkit.validation`).

---

## 5. Findings

* **Pooled amplitude for `GaussianProcess(shared_kernel=True)` (not changed in `uqkit`)**: Per `uqkit` D18, when
  `shared_kernel=True` is used on multi-output `Y (n, m)`, `uqkit` standardises the outputs by a single *pooled* RMS
  and fits one shared signal amplitude across all outputs. Consequently, every output receives the **same** absolute
  predictive standard deviation `σ` regardless of output scale. On the 32-run steady `level0` campaign (`cd ~ 4–10`,
  `cl ~ ±0.3`, `dp ~ 0.04–0.24`, `La ~ 0.02–0.14`), this made `σ` for `dp` ~75× too large, `La` ~25× too large, and
  `cd` ~0.5× too small. Minimal reproduction:
  ```python
  gp = GaussianProcess(kernel="matern52", shared_kernel=True).fit(U, np.column_stack([y_small, 100 * y_big]))
  _, sd = gp.predict(U_test, return_std=True)
  assert np.allclose(sd[:, 0], sd[:, 1])  # identical absolute sigma for 100x different scales
  ```
  Mitigation in `ufe_gui` (without changing `uqkit`): Tab 4 and `backend_analysis.py` default to `shared_kernel=False`
  (independent GP per output), warn whenever `shared_kernel=True` is chosen on outputs whose scales differ by > 10×,
  and run CV on the exact same multi-output model that is fitted.
* **Pickling `FieldSurrogate` across `ProcessJob`**: `uqkit.surrogate.FieldSurrogate` stores `self.factory = surrogate_factory`
  on the fitted instance. Passing a `lambda` as `surrogate_factory` causes `multiprocessing.Queue` to fail silently in
  its feeder thread when returning a fitted `FieldSurrogate` from a spawned child. Resolved in `backend_analysis.py` by
  using a top-level picklable `_ScalarFactory` class.

---

## 6. Known limits / not done in Phase 2

* Optional active subspace with exact `model.gradient` (§4.2) was deferred; all core scalar/field surrogates and
  Sobol/PCE/HSIC/Morris/Field Sobol methods are implemented.
* `campaign/design_stability.csv` import loads scalar columns (and optional `results.csv` columns); per-run `fields.npz`
  loading from `campaign/runs/<hash>/` is not wired (workstation-only files not in git).
* Phase 3 tabs (**5 Calibration**, **6 Robust optimisation**) are out of scope for Gate P2.

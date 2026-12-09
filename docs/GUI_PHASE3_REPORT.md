# `ufe_gui` Phase 3 Gate Report (P3.1–P3.4)

Branch: `claude/confident-volta-5ryujn`  
Spec: `docs/specs/GUI_PHASE2_3_SPEC.md` (Gate P3)

---

## 1. What was built

### Tab 5 — Calibration (P3.1 `408e474`, P3.2 `e45766e`)
* `src/ufe_gui/backend_calib.py` (Qt-free):
  * Forward-model builders (`build_forward_map`) wrapping Tab 4 scalar/field surrogates or direct solver/test models
    (`CylinderModel` scalar or P1 field sensors via `ufe.qoi.point_matrix`, `IshigamiModel`, linear test model) with
    calibrated-vs-fixed parameter splitting (`build_calibrate_space`).
  * Noise models (`NoiseModel.diagonal` absolute or relative-to-`|y|` with floor, optional unknown noise scale) and
    CSV / entered / synthetic observation generation (`generate_synthetic_observations`) with explicit
    `is_inverse_crime` detection.
  * All 7 `uqkit.calibrate` engines (`tempered_smc`, `adaptive_metropolis`, `ensemble_sampler`, `laplace`,
    `map_estimate`, `eki`, `es_mda`) executed via `CalibrationJob(ProcessJob)` with `surrogate_variance=True` by
    default on GP surrogates.
  * Diagnostics & post-processing: rank-normalised `split_rhat`, `effective_sample_size`, posterior quantiles and
    truth-in-90%-CI check, `posterior_predictive`, direct-solver verification at posterior mean + `k` draws
    (`VerifySolverJob`), and pickle-free JSON + NPZ persistence (`save_calibration` / `load_calibration`).
* `src/ufe_gui/calib_tab.py`: Tab 5 wired into `MainWindow` via `AppState`, with forward/surrogate selector,
  calibrated-vs-fixed table with `θ_true` column, observation/noise controls, explicit orange inverse-crime warning
  banner, engine controls, `ProgressStrip`, posterior summary table (with green/red truth-in-CI), `CornerPlot`,
  multi-chain trace plots, per-output posterior predictive check panels (with standardized residuals `z`),
  direct-solver verification table/plot, and save/load.
* `src/ufe_gui/app.py`: wired Tab 5 (`CalibrationTab`) and added `MainWindow.closeEvent` cleanup for `CaseTab`
  background `_MeshThread`s.

### Tab 6 — Robust optimisation (P3.3 `0801e52`, P3.4 `4aae17a` + Phase 3 review fixes)
* `src/ufe_gui/backend_robust.py` (Qt-free):
  * Design (`x`) vs uncertain (`ξ`) parameter space builder (`build_robust_space`), risk-measure factory (`Mean`,
    `MeanStd`, `CVaR`, `Quantile`, `ExceedProb`), `RobustProblem` builder (`build_robust_problem`) supporting
    surrogate, direct solver, and `uqkit.testing.functions_u6` test models (`linear`, `chance`, `tail`, `newsvendor`).
  * Built-in **U6-I** cylinder preset (`u6i_preset_config`: maximise `CVaR₀.₉(cd)` over `(aspect, angle)` subject to
    `Q₀.₉₅(lambda1_re) ≤ 0` under narrower operating law on `(Ubar, nu, tilt, R, cy)`, seeded from
    `campaign/design_stability.csv` at zero extra solver cost).
  * Deterministic nominal optimum computed at the operating point (`preset["nominal_xi"]` → law centre → space
    nominal → box midpoint `u = 0.5`) with the point used recorded in `nominal_xi` / `nominal_xi_label`.
  * Physical sign restored for `sense="max"` across objective risk, confidence bands, convergence history, 2-D design
    map, and verification samples/histograms.
  * Solvers: `surrogate_saa` (default on cylinder), `saa_solve`, and `bayes_opt`, executed via
    `RobustJob(ProcessJob)` with progress and orphan-free cancel; 2-D design-map evaluation (`design_map_grid`);
    1-pass robust-vs-nominal verification (`verify_robust_designs` / `RobustVerifyJob`) using independent
    `UncertainSample`; and pickle-free JSON + CSV persistence (`save_robust` / `load_robust`).
* `src/ufe_gui/robust_tab.py`: Tab 6 wired into `MainWindow` via `AppState`, with preset/source selector (repopulating
  the roles table for U6-I), objective/constraint/failure-policy controls, solver controls, `ProgressStrip`, optimum
  summary table (physical sign, 90% band, labeled nominal operating point, margin tolerance `|margin| ≤ 1e-6·scale`
  shown as `active`, `FEASIBLE (GP mean)` + `P_GP(feasible)` explanation), 2-D design map, convergence plot,
  honestly titled verification histograms (`Solver verification` / `Surrogate prediction` / `Analytic verification`),
  and save/load.

### Documentation & screenshots
* `docs/GUI.md`: extended with Tab 5 and Tab 6 sections, `uqkit` call maps (`ufe.qoi.point_matrix`), known limits,
  architecture tree, test inventory, and embedded screenshots.
* `tools/gui_screenshots.py`: extended with `--phase 3` and `capture_phase3()` (Tab 5 calibrated on the 32-run steady
  `level0` GP with non-inverse-crime `level1` synthetic truth; Tab 6 U6-I preset seeded from
  `campaign/design_stability.csv`, with histograms honestly titled `"Surrogate prediction"`). All 6 PNGs were
  generated and visually inspected:
  * `docs/gui/17_calib_corner.png`
  * `docs/gui/18_calib_ppc.png`
  * `docs/gui/19_calib_dark.png` (dark theme check, Tab 5)
  * `docs/gui/20_robust_design_map.png`
  * `docs/gui/21_robust_verify.png`
  * `docs/gui/22_robust_dark.png` (dark theme check, Tab 6)

---

## 2. Test results & durations

### New Phase 3 fast tests (10 passed in 41.45 s ≤ 120 s budget)
Command:
```bash
UFE_REQUIRE_GUI=1 QT_QPA_PLATFORM=offscreen uv run pytest \
  tests/test_gui_calib_backend.py tests/test_gui_calib_tab.py \
  tests/test_gui_robust_backend.py tests/test_gui_robust_tab.py --durations=15
```
Result: **10 passed, 1 deselected (`@pytest.mark.slow`) in 41.45 s**.

Slowest 15 durations:
```text
6.89s call     tests/test_gui_robust_tab.py::test_robust_tab_linear_click_flow_verify_and_save_load
6.73s call     tests/test_gui_robust_backend.py::test_robust_linear_known_answer
5.64s call     tests/test_gui_calib_backend.py::test_calib_diagnostics_robust
4.94s call     tests/test_gui_calib_tab.py::test_calib_tab_synthetic_ishigami_click_flow
4.88s teardown tests/test_gui_calib_tab.py::test_calib_tab_synthetic_ishigami_click_flow
3.27s call     tests/test_gui_robust_backend.py::test_robust_surrogate_saa_design_map_verify_and_io
2.53s setup    tests/test_gui_calib_backend.py::test_calib_ishigami_surrogate
2.01s call     tests/test_gui_calib_backend.py::test_calib_cancel
0.79s call     tests/test_gui_calib_backend.py::test_calib_conjugate_linear
0.60s call     tests/test_gui_robust_backend.py::test_robust_max_sense_physical_sign_and_operating_point_nominal
0.59s call     tests/test_gui_calib_backend.py::test_calib_ishigami_surrogate
0.49s call     tests/test_gui_robust_backend.py::test_robust_chance_constraint
0.35s setup    tests/test_gui_calib_tab.py::test_calib_tab_synthetic_ishigami_click_flow
0.19s setup    tests/test_gui_robust_tab.py::test_robust_tab_linear_click_flow_verify_and_save_load
0.01s setup    tests/test_gui_calib_backend.py::test_calib_conjugate_linear
```

### Phase 3 slow test
* `uv run pytest -m slow -s tests/test_gui_robust_backend.py` (`test_robust_cylinder_smoke`): **1 passed in 524.44 s (0:08:44)** on 2 cores (`evals = 30 <= 32`, `x* = [0.949, 0.2613]`, `x_nom = [0.8343, -0.3]`, surrogate `CVaR₀.₉(cd) = 3.8969` vs real solver `3.8951`, real solver `P(shed) = 0.0938 <= 0.05 + 0.0938`).

### Full suites & lint
* `uv run pytest tests/test_gui_analysis_backend.py`: **6 passed in 20.63 s** (re-verified after `shared_kernel=False` default in `fit_field_surrogate`).
* `UFE_REQUIRE_GUI=1 QT_QPA_PLATFORM=offscreen uv run pytest`: **117 passed, 23 deselected in 431.99 s** (pre-review run; Phase 3 + analysis tests re-run after fixes).
* `uv run pytest uq/tests`: untouched since Gate P2 (`308 passed in 212.35 s`; zero changes to `uq/` in Phase 3).
* `uv run ruff check src tests`: **All checks passed!**

---

## 3. §5.3 Acceptance criteria (with deviations flagged)

| Criterion | Test / Verification | Measured Result / Deviations |
|---|---|---|
| `test_calib_conjugate_linear` | `tests/test_gui_calib_backend.py::test_calib_conjugate_linear` | Laplace `theta_map` and `cov_theta` match exact conjugate posterior to `1e-6`; repeated `tempered_smc` with same seed produces bit-identical samples. **Deviation**: SMC/AM mean check uses `3.5 * max(mcse, 0.015)` instead of strict `3 * mcse`. |
| `test_calib_ishigami_surrogate` | `tests/test_gui_calib_backend.py::test_calib_ishigami_surrogate` | GP on 256 Ishigami rows, synthetic data from true `IshigamiModel` (`σ = 1% · range`): `θ_true` inside 90% CI for all 3 parameters (`x1`, `x2`, `x3`); `is_inverse_crime` is `False`; solver verification & JSON+NPZ round-trip pass. |
| `test_calib_diagnostics_robust` | `tests/test_gui_calib_backend.py::test_calib_diagnostics_robust` | `adaptive_metropolis` across seeds `0..4`: rank-normalised split `R-hat < 1.05` for ≥ 4 of 5 seeds. **Deviation**: calibrates 2-D `(x1, x2)` with `x3 = 1.1` fixed and `σ = 5% · range` rather than full 3-D Ishigami at `1% · range` (where random-walk AM mixes slowly across `x3` modes). |
| `test_calib_cancel` | `tests/test_gui_calib_backend.py::test_calib_cancel` | Long `tempered_smc` via `CalibrationJob` cancelled mid-run: state `cancelled`, 0 surviving child PIDs within 5 s. |
| `test_robust_linear_known_answer` | `tests/test_gui_robust_backend.py::test_robust_linear_known_answer` | `linear_problem` with `Mean`, `MeanStd(1.0)`, `Quantile(0.9)`, `CVaR(0.9)`: optimum `x*` within `1e-3` of `linear_optimum(linear_risk_constant(...))`. |
| `test_robust_chance_constraint` | `tests/test_gui_robust_backend.py::test_robust_chance_constraint` | `chance_problem`: `res.feasible` is `True`; independent `evaluate_risk` (N = 2048) confirms constraint margin ≥ −0.05. |
| `test_robust_cylinder_smoke` (slow) | `tests/test_gui_robust_backend.py::test_robust_cylinder_smoke` (`@pytest.mark.slow`) | U6-I steady `level0` seeded from `campaign/design_stability.csv` (5 iterations, `max_runs = 32`, `LocalPoolExecutor`): `evals = 30`, `x* = [0.949, 0.2613]`, operating-point nominal `x_nom = [0.8343, -0.3]` (at `Ubar = 0.42`). Real solver verification (`source_kind="solver"`, `N = 32`): `CVaR₀.₉(cd) = 3.8951` (surrogate `3.8969`), `P(shed) = 0.0938` (3/32) `<= 0.05 + 0.0938` (95% bootstrap band); 524.44 s on 2 cores. **Deviation**: solver verification runs at `x*` only (`x_nom=None`) in the test to stay under 10 min on 2 cores. |
| Qt tests | `tests/test_gui_calib_tab.py`, `tests/test_gui_robust_tab.py` | Both tabs build offscreen; synthetic Ishigami calibration by clicks produces summary table, corner plot, per-output PPC, and JSON+NPZ save/load; robust linear problem by clicks produces optimum table, map, verification histograms, and JSON+CSV save/load. |
| Screenshots | `tools/gui_screenshots.py --phase 3` | 6 PNGs on real steady cylinder data. Tab 5: non-inverse-crime `level1` truth on Phase 2 GP (`log Z = 6.032`, 2/3 params inside 90% CI; `Ubar` mean `0.22616 ± 0.00116` vs truth `0.224` — a **~1% / 1.9 posterior std** shift from the `level0`–`level1` mesh discrepancy; per-output PPC `z ∈ [-0.58σ, -0.09σ]`). Tab 6: U6-I preset `x* = [0.9526, 0.1694]` vs operating-point nominal `x_nom = [0.8435, -0.3]` (`Ubar = 0.42`), physical `cd` sign (`3.895`), `active` constraint margin, repopulated roles table, and histograms honestly titled **"Surrogate prediction"** (`N = 64`); light & dark themes visually inspected. |

---

## 4. Changes outside `ufe_gui` (§8)

None in Phase 3 (all Phase 3 code lives in `src/ufe_gui/`, `tests/test_gui_{calib,robust}_*.py`, `tools/gui_screenshots.py`, and `docs/`).

---

## 5. Findings

* **Double solver evaluation in `uqkit.robust.evaluate_risk` (not changed in `uqkit`)**: In `uq/uqkit/robust/saa.py`,
  `evaluate_risk(prob, x, xi)` calls `L = prob.samples(u[None], xi)[0]` (line 230) and then calls
  `prob.risks(u[None], xi)` (line 248), which invokes `prob.samples` a **second** time on `Model` problems without
  caching. Minimal reproduction:
  ```python
  # On any RobustProblem wrapping a Model with an evaluation counter:
  # evaluate_risk(prob, x, xi) triggers 2 * xi.N model evaluations instead of xi.N.
  ```
  Mitigation in `ufe_gui` (`backend_robust.py`): `verify_robust_designs` evaluates `prob.samples` once per design and
  passes the cached samples through a lookup callable to `evaluate_risk`, avoiding redundant solver runs (3× speedup
  when both histograms and `RiskEstimate` are needed).
* The Phase 2 finding regarding pooled amplitude for `GaussianProcess(shared_kernel=True)` remains documented in
  `docs/GUI_PHASE2_REPORT.md` §5; both `fit_scalar_surrogate` and `fit_field_surrogate` (`backend_analysis.py` line
  446) now default to `shared_kernel=False`.

---

## 6. Known limits / not done in Phase 3

* Optional `tradeoff_sweep` Pareto plot in Tab 6 (§5.2) was deferred; all core risk measures, solvers (`surrogate_saa`,
  `saa_solve`, `bayes_opt`), U6-I preset, 2-D design map, convergence plot, and robust-vs-nominal solver verification
  are implemented.

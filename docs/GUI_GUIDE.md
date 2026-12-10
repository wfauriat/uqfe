# UQ-FE Qt Workbench User Guide

The **UQ-FE Workbench** is a desktop PySide6 + Matplotlib application for running, visualizing, and analyzing 2D finite-element Navier-Stokes simulations (`ufe`) and uncertainty quantification workflows (`uqkit`).

---

## 1. Workstation Setup (Linux / macOS)

### Pull the branch
```bash
git clone https://github.com/wfauriat/uqfe.git
cd uqfe
git checkout autom-build
git pull origin autom-build
```

### Install dependencies with `uv`
```bash
uv sync --extra gui
```
This installs `numpy`, `scipy`, `numba`, `matplotlib`, and `PySide6` into `.venv/`.

### Launch the Workbench
```bash
uv run uqfe-gui
```

---

## 2. Packaging & Desktop Integration

Use `scripts/build_gui_bundle.sh` to install a local launcher or build a standalone executable:

### Option A: Local virtual-environment launcher (default)
```bash
./scripts/build_gui_bundle.sh --mode venv
```
- Syncs `uv sync --extra gui`.
- Installs a CLI wrapper at `~/.local/bin/uqfe-gui`.
- On Linux, installs `~/.local/share/applications/uqfe-workbench.desktop` so **UQ-FE Workbench** appears in your application menu.

### Option B: Standalone PyInstaller bundle
```bash
./scripts/build_gui_bundle.sh --mode pyinstaller
```
- Builds a self-contained executable at `dist/uqfe-gui` bundling `PySide6`, `matplotlib`, `numpy`, `scipy`, `ufe`, `uqkit`, `uqfe_adapter`, and `uqfe_gui`.

---

## 3. Importing Existing Study Datasets

Pre-computed study datasets are stored in `runs/`:
- **Steady campaign**: `runs/steady_study/campaign.json` (paired with `campaign.npz`)
- **Unsteady campaign**: `runs/unsteady_study/campaign.json` (paired with `campaign.npz`)

In the **DoE & Dataset** tab:
1. Click **Import Dataset** (or select a dataset from the quick-load dropdown).
2. Choose `runs/steady_study/campaign.json` or `runs/unsteady_study/campaign.json`.
3. Once loaded, all downstream tabs (**Surrogate & Sensitivity**, **Calibration**, **Optimization**) automatically populate with the dataset's parameters, scalar QoIs, and fields.

---

## 4. Workbench Tabs Walkthrough

### 1. Case & Flow Explorer
- Configure DFG benchmark geometry and flow parameters (`U_max`, `nu`, `cy`, `rx`, `inflow_asymmetry`), regime (`steady` / `unsteady`), and mesh level (`coarse` / `campaign` / `fine`).
- Run a single FE simulation non-blockingly and inspect 2D velocity magnitude, pressure, vorticity, and time-history plots (`C_D(t)`, `C_L(t)` for unsteady).

**Watching the vortex street evolve (Flow Visualizer tab).**
1. In Case Studio, run an `unsteady` case, e.g. `U_max = 1.5`, `nu = 1e-3` (Re = 100), `campaign` mesh, `dt` left on **auto (CFL)**, `t_end = 8`, statistics from `t = 7`, `snapshot_stride = 60` (≈ 20 frames, ~30 s on 2 cores). The automatic step is `0.25 · h_min / (1.5 · U_max)` (≈ 0.0008 on `campaign`, 0.00037 on `fine` at Re = 100); a larger manual `dt` may end with *Velocity exceeded limit*. Use `campaign` or finer: the `coarse` mesh is too dissipative to shed vortices at Re = 100, and shedding needs Re ≈ 66.7 · `U_max` above ~52 with `nu = 1e-3`.
2. In the Flow Visualizer, pick **Field: vorticity** (ω = ∂v/∂x − ∂u/∂y, computed per snapshot by `ufe.postprocess.VorticityProjector`, an L² projection onto P2 that respects curved cylinder edges; each frame is computed once, then cached).
3. Use **Play** or the time slider; the red cursor on the `C_D` / `C_L` / `Δp` strip charts follows the frame.
4. **ω range ±** sets a symmetric color range kept fixed across frames, so vortices can be compared over time. `auto` uses the 95th percentile of |ω| on the last frame (≈ 45–50 for the DFG 2D-2 case); very high values near the cylinder and the walls are clipped.
5. Vorticity is also available for steady runs and for runs reloaded from `.npz`. All P2 fields (speed, u, v, vorticity, phase-independent velocity fields) are drawn at full P2 resolution (vertices + edge midpoints).

### 2. DoE & Dataset
- Edit the `ParameterSpace` table (distributions, bounds, and parameter roles: `uncertain`, `design`, `calibrated`, `fixed`).
- Generate and run a **Design of Experiments** campaign (`Sobol`, `LHS`, `Monte Carlo`, `Morris`) across multiple worker processes with live progress and cancellation, or import/export existing `.json`/`.npz` datasets and CSV summaries.

### 3. Surrogate & Sensitivity
- Fit scalar surrogates (`GP` with Matérn 5/2, Matérn 3/2, or RBF kernels; `PCE` degrees 1–5) and `FieldSurrogate` (`WeightedPOD` with FE mass matrix + GP).
- Inspect K-fold cross-validation metrics ($Q^2$, RMSE, NRMSE, 90%/95% coverage), parity plots with $\pm 2\sigma$ error bars, learning curves, and real-time parameter sliders.
- Compute Sobol ($S_1, S_T$ with bootstrap CIs) and Morris ($\mu^*$ vs $\sigma$) sensitivity indices, plus 2D per-node field Sobol maps.

### 4. Calibration
- Select one or more fitted scalar surrogate observables (e.g., `C_D`, `C_L`, `Delta_p`, `L_a`) and enter observation values `y_obs` and noise `sigma_obs`.
- Optionally click **Generate Synthetic Truth** (using the fitted surrogate or the `fine` mesh FE solver) to simulate noisy observations and verify 95% credible-interval coverage.
- Toggle **Include Surrogate Variance $\Sigma_{\text{surr}}(\theta)$**, choose the inference engine (`Adaptive MH MCMC`, `Ensemble MCMC`, or `Laplace`), and click **Run Calibration** to inspect $\hat{R}$, ESS, acceptance rate, posterior summary table, and marginal/trace/2D pairwise scatter plots.

### 5. Optimization
- Select a fitted scalar surrogate objective (**Minimize** or **Maximize**) and assign parameter roles (**Design**, **Uncertain**, or **Fixed**).
- Choose a risk measure (`cvar`, `var`, `mean_std`, `mean`, with $\alpha$ / $\kappa$) and solver (`SAA (CRN Sobol)` or `Bayesian Optimization` with `EI` / `LCB` / `PI`).
- Click **Run Optimization** to compare the **Nominal** vs **Robust** design across CRN scenarios (Mean, Std, VaR, CVaR) and visualize convergence and risk distributions.

### 6. Logs & Diagnostics
- View timestamped solver, surrogate, calibration, and optimization logs emitted during the session.

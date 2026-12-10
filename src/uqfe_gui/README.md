# UQ-FE Qt 6 Workbench (`uqfe_gui`)

Desktop PySide6 GUI wrapping the owned 2D Navier–Stokes finite-element solver (`ufe`), uncertainty quantification library (`uqkit`), and adapter (`uqfe_adapter`) for interactive exploration of the DFG flow-around-a-cylinder benchmark.

> Core packages `ufe` and `uqkit` remain strictly GUI-free; `uqfe_gui` is installed via an optional `gui` extra.

## Installation & Launch (Linux / macOS)

```bash
git checkout autom-build && git pull
uv sync --extra gui
uv run uqfe-gui
```

Optional local packaging:

```bash
# Install ~/.local/bin/uqfe-gui + Linux .desktop entry
./scripts/build_gui_bundle.sh --mode venv

# Or build a standalone Unix bundle in dist/uqfe-gui
./scripts/build_gui_bundle.sh --mode pyinstaller
```

## Themes (Dark Mode & Light Mode)

- At startup, `uqfe-gui` **auto-detects your OS dark/light color scheme** and applies a matching high-contrast Qt stylesheet + synchronized Matplotlib canvas colors.
- You can switch themes live at any time via **View → Theme → Dark Mode / Light Mode**.

## Saving & Loading Single Runs

You can save any steady or unsteady simulation run to disk and reload it later in the **Flow Visualizer**:

- **Default directory**: `runs/single_runs/` (created automatically; gitignored under `runs/`).
- **Save**:
  - From **Tab 2 (Flow Visualizer)**: click **Save Run (.npz)...**
  - Or from the menu bar: **File → Save Single Run (.npz)...** (`Ctrl+S`)
- **Load**:
  - From **Tab 2 (Flow Visualizer)**: click **Load Run (.npz)...**
  - Or from the menu bar: **File → Load Single Run (.npz)...** (`Ctrl+O`)
- **What is saved**: compressed `.npz` archive containing regime, mesh level, geometry & physical parameters, scalar QoIs, all 1D fields (`u`, `v`, `p`, `speed`, `u_mean`, `tke_2d`, `u_harm1_amp`, `u_phase0`), unsteady force/pressure time histories (`t`, `cd`, `cl`, `dp`), and unsteady animation snapshot arrays (`snapshots_t`, `snapshots_u`, `snapshots_v`, `snapshots_p`).
- **Programmatic save/load** (from any script):
  ```python
  from uqfe_gui.state import save_flow_bundle, load_flow_bundle
  save_flow_bundle("runs/single_runs/my_run.npz", bundle)
  bundle = load_flow_bundle("runs/single_runs/my_run.npz")
  ```

## Loading Existing UQ Campaign Datasets

- In **Tab 3 (DoE & Dataset)** or via **File → Import Campaign Dataset...**, load any `StudyDataset` `.json`/`.npz` pair (for example `runs/steady_study/campaign.json` or `runs/unsteady_study/campaign.json`).
- Once loaded, Tabs 4, 5, and 6 automatically populate with the dataset's parameters, scalars, and fields.

## Workbench Tabs

| Tab | Capabilities |
|---|---|
| **1. Case Studio** | Configure inflow, viscosity, obstacle geometry (`cx, cy, rx, ry, angle`), mesh level (`coarse`/`campaign`/`fine`/`verify`), and regime. Live geometry validation + mesh preview; non-blocking single-case runs, exact parametric derivatives, and ARPACK Hopf $\mathrm{Re}_c$ stability. |
| **2. Flow Visualizer** | Interactive FE triangulation plots (`tripcolor` / `tricontourf`) at full P2 resolution, speed / velocity / pressure / **vorticity** (fixed, adjustable ±ω color range), unsteady time/phase scrubber + play/pause animation, synchronized $C_D(t)/C_L(t)/\Delta p(t)$ strip charts, phase-independent vs instantaneous toggle, **Save/Load Run (.npz)**, and PNG export. |
| **3. DoE & Dataset** | Parameter space editor (distributions & roles), resumable parallel DoE campaign runner (MC, LHS, Sobol, Morris), Import/Export `runs/*` datasets, and color-coded `RunStatus` table. |
| **4. Surrogate & SA** | Fit GP, PCE, and FE-mass-weighted `FieldSurrogate`; K-fold CV metrics, parity plots, learning curves, real-time parameter-slider surrogate explorer, Sobol/Morris indices, and 2D per-node field Sobol maps. |
| **5. Calibration** | Synthetic truth generator (surrogate or `fine` FE), observation noise $\Sigma_{\text{obs}}$, $\Sigma_{\text{surr}}(\theta)$ toggle, Laplace / Adaptive MH / Ensemble MCMC, $\hat{R}$/ESS diagnostics, and posterior/trace plots. |
| **6. Optimization** | Design vs Uncertain parameter roles, Mean / Mean–std / VaR / CVaR risk measures, SAA (CRN Sobol) & GP Bayesian Optimization (EI/LCB/PI), and nominal-vs-robust comparisons. |

## Headless Testing

```bash
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 uv run pytest tests/test_gui_headless.py -v
```

See also [docs/GUI_GUIDE.md](../../docs/GUI_GUIDE.md) for a full walkthrough.

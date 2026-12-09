# `ufe_gui`: desktop GUI for the `ufe` solver (Phase 1)

A PySide6 front end for the owned solver. Phase 1 covers a single case: set it up, check its mesh, run it, and look
at the results. Campaigns, surrogates and sensitivity (Phase 2), and calibration and robust optimisation (Phase 3)
come later.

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
| **1 Case** | Presets (DFG 2D-1 steady, DFG 2D-2 von Kármán). Mesh level and curved or straight obstacle cells. Geometry: centre, area-equivalent radius, ellipse aspect and angle, channel size. Physics: ν, Ubar, inflow tilt, ramp. Solver: IPCS (dt with a *Suggest* button, T, phase-invariant statistics window, limit-cycle phases, snapshots) or steady Newton (leading eigenvalues, exact sensitivities). Live derived quantities: Re, regime hint, number of steps, run identity (config hash), and a warning when a value leaves the verified range. Mesh preview with the morphing quality report (angles, Jacobian ratios); an invalid geometry shows `MESH_FAIL`, never a crash. |
| **2 Run and fields** | Run and Stop, progress with ETA, live C_D, C_L and Δp history. Summary table with every value the runner reports, and the failure status and message when a run fails (`CFL_BLOWUP`, `MESH_FAIL`, `NO_CONVERGENCE`, ...). Field viewer: steady \|u\| with streamlines, pressure, vorticity, eigenmodes. Unsteady: mean and RMS fields, harmonic amplitudes, the **phase-locked limit cycle** (animated, one colour scale for all phases) and raw snapshots. Region zoom, mesh overlay, Matplotlib toolbar (zoom, pan, save PNG). |
| File menu | Open or save a case (`.json`, the solver's own `RunConfig` format: `python -m ufe run case.json` runs the same thing). Open or save a run (`.npz`, see below). Default folder: `runs/gui/`. |

![Case tab](gui/1_case_dfg2d2.png)
![Unsteady run: limit-cycle vorticity](gui/6_unsteady_vorticity_cycle.png)

More screenshots in [`docs/gui/`](gui/). To regenerate them (this also checks the whole GUI end to end, with real runs:
about 2 min):

```bash
QT_QPA_PLATFORM=offscreen uv run python tools/gui_screenshots.py --out docs/gui
```

## Design

```
src/ufe_gui/
├── backend.py    Qt-free; the only GUI module that imports ufe. Form values -> RunConfig, derived quantities,
│                 mesh preview, RunJob (solver in a child process), RunBundle (saveable result + field catalogue)
├── case_tab.py   form <-> RunConfig (fields the form does not show are kept), mesh preview in a QThread
├── run_tab.py    run control, live forces, summary, FieldViewer (static and animated fields)
├── canvas.py     Matplotlib canvas + toolbar following the theme
├── theme.py      light / dark Fusion palettes (auto-detected)
└── app.py        main window, menus, log panel, `ufe-gui` entry point
```

* **Runs in a separate process** (`multiprocessing`, spawn). An unsteady run takes 50 s to 10 min of Numba and
  sparse-solver time: in a thread it would freeze the window and could not be stopped. Stop kills the process.
  Progress comes from the one change to the solver core: an optional `callback` argument of `ufe.runner.run`, which
  sends plain dicts (`setup`, then `step` about 400 times per run). It cannot change the run.
* **The form never loses information**: loading a case and reading it back gives the same config hash (tested for
  both presets), and values outside the advisory ranges are kept with a warning, not clamped.
* **Run bundle** (`ufe_gui.bundle/1`): one compressed `.npz`, no pickles: JSON metadata (config, status, summary),
  histories, fields, snapshots, mesh points and cells, eigenvalues and eigenmodes. Readable with plain numpy.
  Phase 1 does not use the solver's on-disk run cache (`out_dir`), because reloading from it drops snapshots and
  eigenmodes.

## Tests

`tests/test_gui_backend.py` (no Qt): presets and derived quantities, mesh failure as data, a steady run in the child
process, bundle round trip, progress and cancel, a failed run reported with its status, animated field views.
`tests/test_gui_app.py` (offscreen Qt): form round trip and warnings, `MESH_FAIL` preview, a real run through the Run
button, then save and reload, Stop, animation controls, theme switch. The Qt tests are **skipped with the reason
shown** when PySide6 or the Qt system libraries are missing; `UFE_REQUIRE_GUI=1` turns that skip into a failure.

## Known limits (Phase 1)

* One run at a time; no queue, no run history panel (use Save run).
* The *Suggest* time step scales the verified DFG 2D-2 values (level0 5e-4, level1 3.5e-4, level2 2.5e-4 at Ubar = 1)
  by 1/Ubar and R/0.05. It is a guide, not a guarantee; a blow-up is reported as `CFL_BLOWUP` with its time.
* The steady solver reports no per-iteration progress (busy indicator only).
* Dark theme: the Matplotlib toolbar icons stay dark (hard to see); the plots themselves follow the theme.
* Only checked offscreen (screenshots) in a Linux VM; real-desktop details (HiDPI, Wayland) still need a check.

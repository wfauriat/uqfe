# Owned FE flow solver wrapped in UQ

A small 2D finite-element solver for incompressible flow (`ufe`) and a solver-independent uncertainty-quantification
library (`uqkit`), built from scratch on numpy / scipy / numba / matplotlib and developed together on the
cylinder-in-channel problem: the DFG benchmark of Schäfer & Turek (1996) and its von Kármán vortex street.

The whole stack is owned: mesh generation and morphing, finite elements, time stepping, Newton solver, sensitivities
and linear stability on the solver side; designs, field reduction, surrogates, sensitivity analysis, Bayesian
calibration and robust optimisation on the UQ side. No FE, meshing or UQ framework is used (scikit-learn only as a
test oracle / baseline).

Plan, decisions and detailed status: [`PLAN.md`](PLAN.md) (sections 1–13, then the dated addenda A.1–A.21).

## Key results

| What | Result | Details |
|---|---|---|
| DFG 2D-1 (steady, Re = 20) | C_D = 5.5793, C_L = 0.010625, Δp = 0.11747, L_a = 0.08459 on level2: all four inside the reference intervals | [`DFG_RESULTS.md`](docs/verification/DFG_RESULTS.md) |
| DFG 2D-2 (von Kármán street, Re = 100) | St = 0.3004, C_D,max = 3.228, C_L,max = 1.005, Δp = 2.492 on level1 (about 4 min): all four inside | [`DFG_RESULTS.md`](docs/verification/DFG_RESULTS.md) |
| Verification ladder | optimal convergence orders for Poisson (P1/P2, curved boundaries), Stokes, Kovasznay; inf-sup stability; IPCS second order in time for the velocity (first order for the pressure) | [`S2_VERIFICATION.md`](docs/verification/S2_VERIFICATION.md) |
| Onset of shedding | Hopf point of the steady branch Re_c = 48.68 / 48.76 / 48.92 on levels 0 / 1 / 2 (St_c ≈ 0.267), from linear stability | [`S3_RESULTS.md`](docs/verification/S3_RESULTS.md) |
| Steady UQ (5-D, physics + geometry) | surrogate CV, Sobol and active subspaces with exact solver gradients, calibration against a finer-mesh truth | [`S4_STUDY.md`](docs/verification/S4_STUDY.md), [`S6_STUDY.md`](docs/verification/S6_STUDY.md) |
| Joint steady / unsteady campaign | 128-point LHS over 7 parameters, classified by linear stability (46 steady, 82 shedding), all runs OK; per-regime scalar and field surrogates, Sobol indices, Re_c neutral surface | [`CAMPAIGN_ANALYSIS.md`](docs/verification/CAMPAIGN_ANALYSIS.md), [interactive viewer](#campaign-viewer) |
| Unsteady calibration (U5) | leave-one-out over the 80 clean shedding runs: pooled 90 % coverage 0.900 (scalars + 8 wake probes) | `PLAN.md` A.20–A.21 |
| Robust design (U6-I) | maximise the guaranteed drag of the obstacle subject to P(shedding) ≤ 5 %: robust design sheds in 4.7 % of verification runs, the nominal optimum in 42 % | [`u6i_cylinder_robust.json`](docs/verification/u6i_cylinder_robust.json), `PLAN.md` A.18 |

Milestones (PLAN §10, status in A.1 and the later addenda): M0–M3 done (solver, `uqkit` core, first end-to-end
study); M4 (unsteady UQ) campaign, surrogates, sensitivity and calibration done (A.17, A.20, A.21); M5 robust
optimisation (U6) done, multi-fidelity (U7) not started; M6 (cluster executor, harder physics) not started.

## Repository layout

| Path | Content |
|---|---|
| `src/ufe/` | Solver package. `mesh/`: DistMesh-style generator, curved boundaries, harmonic-extension morphing of a template mesh (fixed topology across geometry samples). `fem/`: Lagrange P_k spaces, quadrature, isoparametric geometry (circle / ellipse). `physics/`: Taylor–Hood Navier–Stokes operators. `solvers/`: IPCS time stepping, steady Newton / Picard with continuation, parametric sensitivities, linear stability. `qoi.py`: forces, probes, phase-invariant statistics and limit-cycle fields. `cases/`: the `cylinder_channel` case family and the DFG presets. `runner.py` + `__main__.py`: runs and CLI. `uq.py`: `CylinderModel`, the only bridge to `uqkit`. Specs: [`S1_S2`](docs/specs/S1_S2_SPEC.md), [`S3`](docs/specs/S3_SPEC.md), [`S4`](docs/specs/S4_SPEC.md), [`S5_S6`](docs/specs/S5_S6_SPEC.md) |
| `src/ufe_gui/` | Optional desktop GUI (PySide6) over `ufe` and `uqkit`, six tabs: case set-up with mesh preview, single runs with live forces and a field viewer, campaigns (design, resumable runs, dataset), surrogates and sensitivity, Bayesian calibration, robust optimisation. Qt-free backend modules (`backend*.py`) hold all calls to the libraries; solver work runs in child processes with progress and clean cancel. Guide: [`docs/GUI.md`](docs/GUI.md); gate reports: [`GUI_PHASE2_REPORT.md`](docs/GUI_PHASE2_REPORT.md), [`GUI_PHASE3_REPORT.md`](docs/GUI_PHASE3_REPORT.md) |
| `uq/` | `uqkit`, its own package: `core` (parameters, datasets, resumable stores), `exec` (studies, process pools), `design`, `reduce` (weighted POD, KL), `surrogate` (GP, PCE, field surrogates), `validation`, `sensitivity` (Sobol, Morris, HSIC, active subspaces, field Sobol), `calibrate` (Laplace, MCMC, SMC, EKI / ES-MDA), `robust` (risk measures, SAA, surrogate SAA, Bayesian optimisation). Quickstart: [`uq/README.md`](uq/README.md); decisions: [`uq/docs/DECISIONS.md`](uq/docs/DECISIONS.md); specs: [`UQ_WRAPPER_SPEC.md`](docs/specs/UQ_WRAPPER_SPEC.md), [`U6_SPEC.md`](docs/specs/U6_SPEC.md) |
| `tests/`, `uq/tests/` | `ufe` and GUI tests (fast suite + `slow` DFG benchmarks and long studies) and `uqkit` tests |
| `benchmarks/` | Long studies that regenerate the verification documents: DFG (`dfg_study.py`), S3 (`s3_study.py`, `s3_probe.py`), geometry UQ (`s4_geometry_study.py`), steady UQ (`s6_steady_study.py`), joint campaign (`campaign_design.py`, `run_campaign.py`, `campaign_analysis.py`), unsteady calibration (`u5_unsteady_study.py`, `u5_posterior_viz.py`), robust optimisation (`u6b_*_demo.py`, `u6i_cylinder_robust.py`) |
| `campaign/` | Joint campaign: design with stability labels (`design_stability.csv`), results (`results.csv`), analysis report and figures (`analysis/`), interactive viewer (`viewer/`). The run directories themselves (`campaign/runs/`) are not in git |
| `docs/verification/` | Verification ladder, benchmark and study reports (`*.md`) with their machine-readable results (`*.json`, `*.csv`) |
| `docs/theory/` | Theory companion: [`theory_v2.pdf`](docs/theory/theory_v2.pdf) (curated, solver and UQ mathematics), [`theory.pdf`](docs/theory/theory.pdf) (first version); `checks/` checks the formulas of the text against the code |
| `docs/specs/` | Work-package specifications (solver S1–S6, UQ wrapper, U6, theory document, GUI phases 2–3) |
| `SPEC_HIGH_LEVEL.md`, `SPEC_DETAILED.md` | Briefs for rebuilding the whole stack from scratch: what to build and how success is measured (high level), and the prescribed architecture and algorithms (detailed) |
| `tools/` | `smoke.py` (install check: one steady and one unsteady run with plots), `gui_screenshots.py` (drives the GUI offscreen through a full session: end-to-end check and the screenshots in `docs/gui/`), `render_fields.py` / `render_snapshots.py` (PNG / GIF of a stored run), `render_campaign.py` + `export_viewer_model.py` (campaign viewer assets), `transcript/` (session transcripts to HTML) |
| `integration/` | Integration probe: the frozen prototype solver as a `uqkit` model, used to test `uqkit` on real data before `ufe` existed |
| `toy/`, `bench/` | Frozen prototypes and micro-benchmarks from the planning phase (kept for reference; `integration/` still runs on `toy/`) |
| `transcripts/` | Sanitised session transcripts of the project (`shared/*.jsonl`) and the assembled HTML transcript |
| `CLAUDE.md` | The project's initial brief, as instructions for the coding assistant |

## Setup

Python ≥ 3.13 and [`uv`](https://docs.astral.sh/uv/):

```bash
unset PYTHONPATH            # on the workstation: a spack view leaks an incompatible numpy
uv sync                     # installs ufe and uqkit (editable) + pytest / ruff into .venv
```

Tests (a few minutes each; the `ufe` suite pins BLAS threads itself):

```bash
uv run pytest               # ufe fast suite; `-m slow` runs the DFG benchmarks and long studies
uv run pytest uq/tests      # uqkit suite
uv run ruff check src tests
```

The repository's pytest options already include `-q` and `-m 'not slow'`.

## `ufe` quickstart

Command line (results go to `runs/ufe/<hash>/` unless `--out` is given):

```bash
uv run python -m ufe preset dfg-2d1                                   # Re = 20, steady Newton solver (~5 s)
uv run python -m ufe preset dfg-2d2 --level level1 --T 8 --dt 3.5e-4  # Re = 100 von Kármán street, IPCS (~4 min)
uv run python -m ufe critical-re --level level0                       # Hopf point of the steady branch (~1 min)
uv run python -m ufe preset dfg-2d2 --print-config > my.json          # edit, then:
uv run python -m ufe run my.json --out runs/ufe
uv run python -m ufe.verification --quick --out runs/verification    # verification ladder, coarse (without --out it rewrites docs/verification/)
uv run python tools/smoke.py                                          # one steady + one unsteady run with plots in runs/smoke/
```

Python:

```python
from ufe.cases import PRESETS
from ufe.runner import run

r = run(PRESETS["dfg-2d2"].replace(physics={"nu": 1.2e-3}, numerics={"T": 4.0}), out_dir="runs/ufe")
r.status, r.summary["St"], r.history["cl"]          # failures are data: r.status is a Status code, not NaN

s = run(PRESETS["dfg-2d1"].replace(physics={"nu": 5e-4}, outputs={"sensitivities": ["nu", "tilt"], "stability": 4}))
s.summary["cd"], s.summary["dcd_dnu"], s.summary["lambda1_re"], s.summary["stable"]   # QoI, derivative, stability
```

The solver as a UQ model, with a resumable campaign (re-running continues where it stopped):

```python
from ufe.uq import CylinderModel, default_space
from uqkit.design import Sobol
from uqkit.exec import LocalPoolExecutor, Study

if __name__ == "__main__":      # needed by the process pool when run as a script
    model = CylinderModel(mode="steady", level="level0",
                          space=default_space("steady", include_geometry=("R", "cy", "aspect", "angle")))
    with LocalPoolExecutor(workers=6, blas_threads=1) as ex:
        ds = Study(model, Sobol(), "runs/steady_demo", seed=0).run(ex, n=32)
    print(ds.valid().sum(), ds.scalar_names)
```

For `uqkit` on its own (designs, surrogates, sensitivity, calibration, robust optimisation on test functions), see
[`uq/README.md`](uq/README.md); the `benchmarks/` scripts show complete studies on the solver.

## Desktop GUI

```bash
uv sync --extra gui         # adds PySide6; ufe and uqkit do not depend on it
uv run ufe-gui              # or: uv run python -m ufe_gui [case.json | run.npz] [--theme dark]
```

Six tabs: **1 Case** (presets, geometry, physics, solver options, mesh preview with quality), **2 Run and fields**
(live forces, summary, field viewer with the animated limit cycle), **3 Campaign** (parameter space, design, cost
estimate, resumable campaign with per-run progress, dataset table, campaign CSV import), **4 Surrogates and
sensitivity** (GP / PCE / field surrogates with cross-validation, slice explorer, Sobol, Morris, HSIC, field Sobol
maps, regime split), **5 Calibration** (synthetic or entered data, seven engines, diagnostics, posterior predictive
check, solver verification), **6 Robust optimisation** (risk measures and constraints, SAA / surrogate SAA / Bayesian
optimisation, design map, robust vs nominal verification by the solver). See [`docs/GUI.md`](docs/GUI.md).

On a bare Linux machine Qt also needs `libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3`. The GUI tests skip
when PySide6 or these libraries are missing; set `UFE_REQUIRE_GUI=1` to make that a failure.

## Reproducing the studies

Each script writes its report and figures (see its docstring for options). Times are for the workstation (14 cores).

| Study | Command | Cost |
|---|---|---|
| DFG benchmarks, all levels | `uv run python benchmarks/dfg_study.py --workers 7` | ~12 min |
| Newton, sensitivities, Re_c | `uv run python benchmarks/s3_study.py --workers 4` | ~4 min |
| Geometry UQ (5-D) | `uv run python benchmarks/s4_geometry_study.py` | a few minutes |
| Steady end-to-end UQ | `uv run python benchmarks/s6_steady_study.py` | a few minutes |
| Joint campaign: design + stability labels | `uv run python benchmarks/campaign_design.py --n 128 --workers 4` | ~10 min (one steady solve + eigenvalues per point) |
| Joint campaign: runs (resumable) | `uv run python benchmarks/run_campaign.py --dry-run`, then `--workers 6` | hours (see `--dry-run`) |
| Campaign analysis | `uv run python benchmarks/campaign_analysis.py` | minutes (needs `campaign/runs/`) |
| Unsteady calibration (U5) | `uv run python benchmarks/u5_unsteady_study.py`, `benchmarks/u5_posterior_viz.py` | ~15 s / ~17 min |
| Robust design (U6-I) | `uv run python benchmarks/u6i_cylinder_robust.py` | ~10 min on 4 cores |

<a id="campaign-viewer"></a>
## Campaign viewer

Open [`campaign/viewer/index.html`](campaign/viewer/index.html) in a browser: no server, no install. The exported
surrogates (`model.js`) predict at any slider setting: stable / shedding regime and Re_c at the current geometry,
scalar QoIs with uncertainty, and dimensionless fields drawn on the predicted (morphed) mesh, including the animated
phase-locked vorticity cycle. The "nearest solver run" images need the rendered runs in `campaign/viewer/assets/`,
which are not in git: regenerate them with `tools/render_campaign.py` on a machine that has `campaign/runs/`, and the
model with `tools/export_viewer_model.py`.

## Conventions

* **Run identity**: every run is described by a `RunConfig` (JSON round-trip); its identity is the sha256 of the
  canonical JSON (`cfg.hash`). With `out_dir`, results are stored under `<out_dir>/<hash[:16]>/` and reused, and a run
  can be continued bit-identically from its `state.npz`.
* **Failures are data**: a diverged, unconverged or geometrically invalid run returns an explicit status
  (`CFL_BLOWUP`, `MESH_FAIL`, `NO_CONVERGENCE`, …), never NaN outputs flagged as success; `uqkit` datasets keep these
  rows and every method states how it treats them.
* **Threads**: run eigen-solves, campaigns and benchmarks with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`
  (concurrent multi-threaded processes slow ARPACK down by up to 10×); `LocalPoolExecutor(blas_threads=1)` does it for
  its workers.
* **Time steps**: the IPCS scheme is CFL-limited; dt = 5e-4 / 3.5e-4 / 2.5e-4 on levels 0 / 1 / 2 at Ubar = 1 are the
  verified values (scale by 1/Ubar).

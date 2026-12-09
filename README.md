# Owned FE flow solver wrapped in UQ

A small, owned 2D finite-element incompressible-flow solver (`ufe`) and a solver-independent UQ library (`uqkit`),
developed together on the cylinder-in-channel (von Kármán street) problem. Plan and status: [`PLAN.md`](PLAN.md).

| Path | Content |
|---|---|
| `src/ufe/` | solver package (S-track): mesh + harmonic-extension morphing (S4), FE (P1/P2, isoparametric circle/ellipse geometry), Taylor–Hood NS operators, IPCS and steady (Newton / Picard) solvers, continuation, parametric sensitivities, linear stability, phase-invariant QoIs/fields (S5), `ufe.uq` adapter (S6), declarative case families & tag registry, runner + CLI. Specs: [`S1_S2_SPEC.md`](docs/specs/S1_S2_SPEC.md), [`S3_SPEC.md`](docs/specs/S3_SPEC.md), [`S4_SPEC.md`](docs/specs/S4_SPEC.md), [`S5_S6_SPEC.md`](docs/specs/S5_S6_SPEC.md) |
| `src/ufe_gui/` | optional desktop GUI (PySide6, `uv sync --extra gui`, then `ufe-gui`): case set-up with mesh preview, runs in a separate process with live forces, field viewer incl. the animated limit cycle. Guide: [`docs/GUI.md`](docs/GUI.md) |
| `uq/` | `uqkit` UQ library (U-track): parameters, datasets, designs, reduction, surrogates, sensitivity, calibration. Spec: [`docs/specs/UQ_WRAPPER_SPEC.md`](docs/specs/UQ_WRAPPER_SPEC.md) |
| `integration/` | integration probe: the prototype solver as a `uqkit.Model`, campaigns and analyses |
| `toy/`, `bench/` | frozen prototypes (the probe still runs on `toy/`) |
| `docs/verification/` | verification ladder, DFG benchmark results, S3 results (Newton, sensitivities, critical Re), S4 geometry morphing & 5-D UQ study, S6 steady UQ study |
| `benchmarks/` | long benchmark studies (`dfg_study.py`, `s3_study.py`, `s4_geometry_study.py`, `s6_steady_study.py`) |

## Setup

```bash
unset PYTHONPATH          # on the workstation: a spack view leaks an incompatible numpy
uv sync                   # installs ufe and uqkit (editable) + pytest/ruff into .venv
.venv/bin/python -m pytest                 # ufe fast suite (~30 s); `-m slow` runs the DFG benchmarks
.venv/bin/python -m pytest uq/tests        # uqkit suite
```

## `ufe` quickstart

```bash
python -m ufe preset dfg-2d2 --level level1 --T 8 --dt 3.5e-4    # Re = 100 von Kármán street (IPCS)
python -m ufe preset dfg-2d1                                       # Re = 20, steady Newton solver
python -m ufe critical-re --level level1                           # Hopf point of the steady branch (Re_c ~ 48.8)
python -m ufe preset dfg-2d2 --print-config > my.json && python -m ufe run my.json --out runs/ufe
python -m ufe.verification                                         # regenerates docs/verification/S2_VERIFICATION.md
```

```python
from ufe.cases import PRESETS
from ufe.runner import run

r = run(PRESETS["dfg-2d2"].replace(physics={"nu": 1.2e-3}, numerics={"T": 4.0}), out_dir="runs/ufe")
r.status, r.summary["St"], r.history["cl"]          # failures are data: r.status is a Status code, not NaN

s = run(PRESETS["dfg-2d1"].replace(physics={"nu": 5e-4}, outputs={"sensitivities": ["nu", "tilt"], "stability": 4}))
s.summary["cd"], s.summary["dcd_dnu"], s.summary["lambda1_re"], s.summary["stable"]   # QoI, derivative, stability

from ufe.uq import CylinderModel, default_space
from uqkit.design import Sobol
from uqkit.exec import LocalPoolExecutor, Study

model = CylinderModel(mode="steady", level="level0", space=default_space("steady", include_geometry=("R", "cy", "aspect", "angle")))
with LocalPoolExecutor(workers=6, blas_threads=1) as ex:
    ds = Study(model, Sobol(), "runs/steady_demo", seed=0).run(ex, n=32)
```

Eigen-solves and benchmarks should run with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` (concurrent
multi-threaded processes slow ARPACK down by up to 10×; the test suite pins threads itself).

Runs are identified by the sha256 of their canonical JSON configuration (`cfg.hash`), results are stored under
`<out_dir>/<hash[:16]>/` and reused, and every run can be continued bit-identically from its `state.npz`.

"""Command line: ``python -m ufe run CONFIG.json`` / ``python -m ufe preset dfg-2d2 --level level0 --T 1`` /
``python -m ufe critical-re --level level1 --bracket 40 60`` (Hopf point of the steady branch, S3)."""

from __future__ import annotations

import argparse
import json
import sys

from ufe.cases import PRESETS
from ufe.config import RunConfig
from ufe.runner import run


def _report(res) -> int:
    print(json.dumps(res.to_json(), indent=1, sort_keys=True))
    if res.path:
        print(f"-> {res.path}")
    return 0 if res.ok else 1


def _critical(cfg, bracket, tol) -> int:
    import time

    from ufe.solvers.stability import critical_reynolds
    from ufe.status import SolverFailure

    t0 = time.time()
    try:
        cp = critical_reynolds(cfg, bracket, tol, progress=True)
    except SolverFailure as e:
        print(json.dumps(dict(status=e.status.name, message=e.message)))
        return 1
    print(json.dumps(dict(level=cfg.mesh.level, Re_c=cp.Re_c, omega_c=cp.omega_c, St_c=cp.St_c,
                          evaluations=len(cp.history), wall=round(time.time() - t0, 1)), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ufe", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run a JSON configuration")
    p.add_argument("config")
    p.add_argument("--out", default="runs/ufe")
    p.add_argument("--restart")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("preset", help=f"run a named preset ({', '.join(PRESETS)})")
    p.add_argument("name", choices=sorted(PRESETS))
    p.add_argument("--level")
    p.add_argument("--T", type=float)
    p.add_argument("--dt", type=float)
    p.add_argument("--geometry-order", type=int, choices=(1, 2))
    p.add_argument("--out", default="runs/ufe")
    p.add_argument("--restart")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--print-config", action="store_true", help="print the configuration and exit")
    p = sub.add_parser("critical-re", help="critical Reynolds number of the steady branch (linear stability)")
    p.add_argument("--preset", default="dfg-2d1", choices=sorted(PRESETS))
    p.add_argument("--level", default="level0")
    p.add_argument("--bracket", type=float, nargs=2, default=(40.0, 60.0))
    p.add_argument("--tol", type=float, default=0.01)
    a = ap.parse_args(argv)
    if a.cmd == "critical-re":
        return _critical(PRESETS[a.preset].replace(mesh={"level": a.level}), tuple(a.bracket), a.tol)
    if a.cmd == "run":
        with open(a.config) as f:
            cfg = RunConfig.from_json(f.read())
    else:
        cfg = PRESETS[a.name]
        mesh = {k: v for k, v in (("level", a.level), ("geometry_order", a.geometry_order)) if v is not None}
        num = {k: v for k, v in (("T", a.T), ("dt", a.dt)) if v is not None}
        cfg = cfg.replace(**({"mesh": mesh} if mesh else {}), **({"numerics": num} if num else {}))
        if a.print_config:
            print(cfg.to_json())
            return 0
    return _report(run(cfg, a.out, restart=a.restart, overwrite=a.overwrite, progress=True))


if __name__ == "__main__":
    sys.exit(main())

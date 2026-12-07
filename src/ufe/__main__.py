"""Command line: ``python -m ufe run CONFIG.json`` / ``python -m ufe preset dfg-2d2 --level level0 --T 1``."""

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
    a = ap.parse_args(argv)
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

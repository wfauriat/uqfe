"""Run an integration-probe campaign with the uqkit Study machinery (resumable, crash-safe).

    python run_probe.py steady 128 [workers]
    python run_probe.py unsteady 64 [workers]
    python run_probe.py stress 32 [workers]        # unsteady with an aggressive dt: real CFL blow-ups at the high-Re corner
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cylinder_model import CylinderModel  # noqa: E402

from uqkit.design import Sobol  # noqa: E402
from uqkit.exec import LocalPoolExecutor, Study  # noqa: E402

CAMPAIGNS = {
    "steady": dict(regime="steady"),
    "unsteady": dict(regime="unsteady"),
    "stress": dict(regime="unsteady", dt=7.0e-4, T=10.0),
}


def main():
    name, n = sys.argv[1], int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    model = CylinderModel(**CAMPAIGNS[name])
    store = os.path.join(HERE, "runs", name)
    t0 = time.time()
    with LocalPoolExecutor(workers=workers) as ex:
        ds = Study(model, Sobol(seed=0), store, seed=0).run(ex, n)
    st = ds.status
    print(f"{name}: {len(st)} rows, {int((st == 0).sum())} OK, statuses {dict(zip(*__import__('numpy').unique(st, return_counts=True)))}, "
          f"wall {time.time() - t0:.0f}s -> {store}")


if __name__ == "__main__":
    main()

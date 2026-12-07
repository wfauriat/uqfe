import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # S3 spec §6: pinned BLAS threads
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ufe.cases import PRESETS  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _single_threaded_blas():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="session")
def dfg2d2():
    """DFG 2D-2 preset (level 0, isoparametric cylinder)."""
    return PRESETS["dfg-2d2"]


@pytest.fixture(scope="session")
def dfg2d1():
    """DFG 2D-1 preset (level 0, steady Newton solver)."""
    return PRESETS["dfg-2d1"]


@pytest.fixture(scope="session")
def steady_l0(dfg2d1):
    """Shared level-0 steady set-up (Re = 20).  Tests that change the viscosity or the boundary data restore them."""
    from ufe.cases.cylinder_channel import setup
    return setup(dfg2d1)


@pytest.fixture(scope="session")
def steady_l0_solution(steady_l0):
    return steady_l0.solver.solve()


@pytest.fixture
def rng():
    return np.random.default_rng(0)

"""S2 verification ladder: observed convergence orders (fast versions of ``python -m ufe.verification``)."""

import numpy as np
import pytest

from ufe import verification as v


@pytest.mark.parametrize("k, l2, h1", [(1, 2, 1), (2, 3, 2)])
def test_poisson_square_orders(k, l2, h1):
    rows = v.poisson_mms("square", k, 1, (4, 8, 16, 32))
    assert abs(v.orders(rows, "L2")[-1] - l2) < 0.15 and abs(v.orders(rows, "H1")[-1] - h1) < 0.15


def test_isoparametric_boundary_restores_p2_orders():
    straight = v.poisson_mms("annulus", 2, 1, (8, 16, 32, 64))
    iso = v.poisson_mms("annulus", 2, 2, (8, 16, 32, 64))
    assert v.orders(straight, "L2")[-1] < 2.3 and v.orders(straight, "H1")[-1] < 1.75     # geometry-limited
    assert v.orders(iso, "L2")[-1] > 2.9 and v.orders(iso, "H1")[-1] > 1.9               # full P2 orders
    assert iso[-1]["L2"] < straight[-1]["L2"] / 10


def test_stokes_taylor_hood_orders():
    rows = v.stokes_mms((4, 8, 16))
    o = {k: v.orders(rows, k)[-1] for k in ("uL2", "uH1", "pL2")}
    assert o["uL2"] > 2.8 and o["uH1"] > 1.9 and o["pL2"] > 1.9, o


def test_infsup_bounded_for_taylor_hood_only():
    th = [r["beta"] for r in v.infsup((4, 8, 12, 16))]
    assert min(th) > 0.4 and max(th) / min(th) < 1.05
    assert max(r["beta"] for r in v.infsup((4, 8), kv=1)) < 1e-6       # P1/P1: spurious pressure modes


@pytest.mark.parametrize("method, max_it", [("picard", 40), ("newton", 6)])
def test_kovasznay_orders(method, max_it):
    rows = v.kovasznay((2, 4, 8), method=method)
    o = {k: v.orders(rows, k)[-1] for k in ("uL2", "uH1", "pL2")}
    assert o["uL2"] > 2.8 and o["uH1"] > 1.9 and o["pL2"] > 1.9, o
    assert all(r["iterations"] <= max_it for r in rows), [r["iterations"] for r in rows]


def test_taylor_green_ipcs_temporal_orders():
    rows = v.taylor_green(dts=(0.02, 0.01, 0.005, 0.0025))
    du, dp = v.orders(rows[:-1], "du", "dt"), v.orders(rows[:-1], "dp", "dt")
    assert np.all(np.abs(du - 2) < 0.1), du          # velocity: second order in time
    assert np.all(np.abs(dp - 1) < 0.15), dp         # pressure: first order (non-rotational incremental scheme)

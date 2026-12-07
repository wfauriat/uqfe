"""DFG benchmark (Schäfer & Turek 1996) with the isoparametric cylinder: long runs, marked slow.

    pytest -m slow tests/test_dfg.py
"""

import pytest

from ufe.cases import PRESETS
from ufe.cases.dfg_reference import BANDS, REFERENCE_2D1, in_band
from ufe.runner import run

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("level", ["level0", "level1", "level2"])
def test_dfg_2d1_steady(level):
    r = run(PRESETS["dfg-2d1"].replace(mesh={"level": level}))
    assert r.ok, r.message
    q = r.summary
    assert in_band("2d1", q)["cd"] and in_band("2d1", q)["La"], q
    assert abs(q["cd"] / REFERENCE_2D1["cd"] - 1) < 1e-3
    if level == "level2":                                   # verification level: every quantity in its band
        assert all(in_band("2d1", q).values()), (q, BANDS["2d1"])
        for k in ("cl", "dp"):
            assert abs(q[k] / REFERENCE_2D1[k] - 1) < 2e-3, (k, q[k])


@pytest.mark.parametrize("level, dt", [("level0", 5e-4), ("level1", 3.5e-4)])
def test_dfg_2d2_periodic(level, dt):
    from ufe.qoi import periodic_qois

    r = run(PRESETS["dfg-2d2"].replace(mesh={"level": level}, numerics={"dt": dt}))
    assert r.ok, r.message
    h = r.history
    q = periodic_qois(h["t"], h["cd"], h["cl"], h["dp"], 0.1, 1.0, t_min=5.0)
    b = in_band("2d2", q)
    assert b["St"] and b["cd_max"] and b["dp_half"], q
    if level == "level0":
        # known level-0 limitation: c_L,max ~ 1.03 (spatial resolution of the wake; independent of dt and of the
        # curved boundary, see docs/verification/DFG_RESULTS.md)
        assert q["cl_max"] < 1.035, q
    else:
        # converges downwards (1.030, 1.005, 0.990 on levels 0-2); FeatFlow's finest exemplary value is 0.9859,
        # slightly below the 1996 interval [0.99, 1.01]
        assert 0.985 <= q["cl_max"] <= 1.01, q

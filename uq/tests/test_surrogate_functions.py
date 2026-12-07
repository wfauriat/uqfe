import numpy as np
import pytest
from scipy.stats import qmc

from uqkit.testing.functions_u3 import (
    borehole,
    branin,
    ishigami_unit,
    ishigami_unit_exact,
    rosenbrock,
    sobol_g,
    sobol_g_exact,
)


def test_analytic_functions_against_known_values():
    U = qmc.Sobol(3, seed=0).random(2**17)
    ex = ishigami_unit_exact()
    y = ishigami_unit(U)
    assert y.mean() == pytest.approx(ex["mean"], abs=0.02)
    assert y.var() == pytest.approx(ex["variance"], rel=0.02)
    a = (0.0, 1.0, 4.5)
    g = sobol_g(U, a)
    assert g.mean() == pytest.approx(1.0, abs=5e-3)
    assert g.var() == pytest.approx(sobol_g_exact(a)["variance"], rel=0.02)
    assert sobol_g_exact(a)["S1"].sum() <= 1.0 <= sobol_g_exact(a)["ST"].sum()
    # Branin minimum at (pi, 2.275) -> 0.397887; Rosenbrock minimum 0 at x = 1 (u = 0.75)
    u = np.array([[(np.pi + 5) / 15, 2.275 / 15]])
    assert branin(u)[0] == pytest.approx(0.397887, abs=1e-4)
    assert rosenbrock(np.full((1, 4), 0.75))[0] == pytest.approx(0.0, abs=1e-12)
    b = borehole(qmc.Sobol(8, seed=1).random(256))
    assert np.all(np.isfinite(b)) and 10 < b.mean() < 150

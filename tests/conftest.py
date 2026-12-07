import numpy as np
import pytest

from ufe.cases import PRESETS


@pytest.fixture(scope="session")
def dfg2d2():
    """DFG 2D-2 preset (level 0, isoparametric cylinder)."""
    return PRESETS["dfg-2d2"]


@pytest.fixture
def rng():
    return np.random.default_rng(0)

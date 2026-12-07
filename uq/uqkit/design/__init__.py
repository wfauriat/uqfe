"""Sampling designs (unit cube), sequential augmentation, sensitivity layouts and metrics.

All designs implement ``uqkit.core.Design``: ``generate(space, n, rng, existing=None)`` returns
``n`` NEW points in ``[0,1]^d`` and optionally expose ``config()`` for ``Study`` hashing.
"""

from uqkit.design import metrics
from uqkit.design.augment import AcquisitionDesign, MaximinAugment
from uqkit.design.factorial import FullFactorial
from uqkit.design.metrics import describe
from uqkit.design.morris import MorrisTrajectories, morris_effects
from uqkit.design.saltelli import SaltelliLayout, SaltelliMatrices
from uqkit.design.sampling import LatinHypercube, MonteCarlo
from uqkit.design.sequences import Halton, Sobol

__all__ = [
    "AcquisitionDesign", "FullFactorial", "Halton", "LatinHypercube", "MaximinAugment",
    "MonteCarlo", "MorrisTrajectories", "SaltelliLayout", "SaltelliMatrices", "Sobol",
    "describe", "metrics", "morris_effects",
]

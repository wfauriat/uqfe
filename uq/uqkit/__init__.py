"""uqkit: solver-independent uncertainty quantification toolkit.

Stage A exposes the data contract (``uqkit.core``), execution (``uqkit.exec``) and
synthetic fixtures (``uqkit.testing``).  Names are re-exported here for convenience.
"""

from uqkit.core import *  # noqa: F401,F403
from uqkit.core import __all__ as _core_all
from uqkit.exec import Executor, LocalPoolExecutor, SerialExecutor, Study

__version__ = "0.1.0"
__all__ = [*_core_all, "Executor", "LocalPoolExecutor", "SerialExecutor", "Study", "__version__"]

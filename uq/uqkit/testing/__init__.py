"""Small synthetic models for tests and examples (no solver involved)."""

from uqkit.testing.models import (
    FlakyModel,
    IshigamiModel,
    SyntheticFieldModel,
    ishigami_exact,
    worker_environment,
)

__all__ = ["FlakyModel", "IshigamiModel", "SyntheticFieldModel", "ishigami_exact",
           "worker_environment"]

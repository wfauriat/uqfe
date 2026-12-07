"""Execution: executors (serial, local spawn pool) and the resumable ``Study``."""

from uqkit.exec.executors import Executor, LocalPoolExecutor, SerialExecutor
from uqkit.exec.study import ConfigMismatchError, Study, evaluate_safely, model_config

__all__ = ["ConfigMismatchError", "Executor", "LocalPoolExecutor", "SerialExecutor", "Study",
           "evaluate_safely", "model_config"]

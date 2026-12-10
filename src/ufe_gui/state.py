"""Session state shared across tabs without tabs reaching into each other."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

__all__ = ["AppState"]


class AppState(QObject):
    """Session state owned by :class:`~ufe_gui.app.MainWindow` and passed to every tab.

    Holds the active parameter space, active dataset (plus store path and model config), fitted
    surrogates by name, and the latest sensitivity / calibration / robust results.
    """

    space_changed = Signal(object)
    dataset_changed = Signal(object)
    surrogates_changed = Signal(object)
    result_ready = Signal(str, object)
    open_single_run = Signal(object)
    open_store = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.space: Any = None
        self.dataset: Any = None
        self.store_path: str | None = None
        self.model_config: dict[str, Any] | None = None
        self.surrogates: dict[str, Any] = {}
        self.results: dict[str, Any] = {}

    def set_space(self, space: Any) -> None:
        self.space = space
        self.space_changed.emit(space)

    def set_dataset(
        self,
        dataset: Any,
        *,
        store_path: str | None = None,
        model_config: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.store_path = store_path
        if model_config is not None:
            self.model_config = model_config
        if dataset is not None and getattr(dataset, "space", None) is not None:
            self.space = dataset.space
            self.space_changed.emit(self.space)
        self.dataset_changed.emit(dataset)

    def set_surrogate(self, name: str, surrogate_obj: Any) -> None:
        self.surrogates[name] = surrogate_obj
        self.surrogates_changed.emit(self.surrogates)

    def remove_surrogate(self, name: str) -> None:
        if name in self.surrogates:
            del self.surrogates[name]
            self.surrogates_changed.emit(self.surrogates)

    def clear_surrogates(self) -> None:
        if self.surrogates:
            self.surrogates.clear()
            self.surrogates_changed.emit(self.surrogates)

    def set_result(self, kind: str, obj: Any) -> None:
        self.results[kind] = obj
        self.result_ready.emit(kind, obj)

    def request_store(self, path: str) -> None:
        self.open_store.emit(path)

    def request_single_run(self, cfg: Any) -> None:
        self.open_single_run.emit(cfg)

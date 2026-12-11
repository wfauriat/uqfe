"""Main window of the ``ufe`` GUI and the ``ufe-gui`` entry point."""

from __future__ import annotations

import argparse
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
)

import ufe
import ufe_gui
from ufe.config import RunConfig
from ufe_gui import backend as be
from ufe_gui.calib_tab import CalibTab
from ufe_gui.campaign_tab import CampaignTab
from ufe_gui.case_tab import CaseTab
from ufe_gui.naca_tab import NacaTab
from ufe_gui.robust_tab import RobustTab
from ufe_gui.run_tab import RunTab
from ufe_gui.state import AppState
from ufe_gui.surrogate_tab import SurrogateTab
from ufe_gui.theme import apply_theme, detect_dark
from ufe_gui.workbench_tab import WorkbenchTab

__all__ = ["MainWindow", "main"]

DEFAULT_DIR = os.path.join("runs", "gui")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"ufe GUI {ufe_gui.__version__}: owned FE flow solver (ufe {ufe.__version__})")
        self.resize(1400, 860)
        self.state = AppState(self)
        self.case_tab = CaseTab()
        self.run_tab = RunTab()
        self.campaign_tab = CampaignTab(self.state)
        self.surrogate_tab = SurrogateTab(self.state)
        self.calib_tab = CalibTab(self.state)
        self.robust_tab = RobustTab(self.state)
        self.workbench_tab = WorkbenchTab(self.state)
        self.naca_tab = NacaTab()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.case_tab, "1  Case")
        self.tabs.addTab(self.run_tab, "2  Run and fields")
        self.tabs.addTab(self.campaign_tab, "3  Campaign")
        self.tabs.addTab(self.surrogate_tab, "4  Surrogates and sensitivity")
        self.tabs.addTab(self.calib_tab, "5  Calibration")
        self.tabs.addTab(self.robust_tab, "6  Robust optimisation")
        self.tabs.addTab(self.workbench_tab, "7  Workbench")
        self.tabs.addTab(self.naca_tab, "8  NACA / SA")
        self.setCentralWidget(self.tabs)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        dock = QDockWidget("Log", self)
        dock.setObjectName("log")
        dock.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)

        for w in (self.case_tab, self.run_tab, self.campaign_tab, self.surrogate_tab, self.calib_tab, self.robust_tab,
                  self.workbench_tab, self.naca_tab):
            w.log.connect(self.log)
        self.case_tab.run_requested.connect(self.start_run)
        self.run_tab.rerun_requested.connect(lambda: self.start_run(self.case_tab.config()))
        self.run_tab.bundle_ready.connect(lambda b: self.statusBar().showMessage(f"run {b.status}", 8000))
        self.naca_tab.bundle_ready.connect(lambda b: self.statusBar().showMessage(f"NACA run {b.status}", 8000))
        self.state.open_single_run.connect(self._open_single_run)
        self.state.open_store.connect(self.campaign_tab.load_store_dir)
        self.resizeDocks([dock], [110], Qt.Orientation.Vertical)
        self._build_menus(dock)
        self.statusBar().showMessage("ready")

    def _open_single_run(self, cfg: RunConfig) -> None:
        if cfg.case == "airfoil_channel":
            self.naca_tab.set_config(cfg)
            self.tabs.setCurrentWidget(self.naca_tab)
        else:
            self.case_tab.set_config(cfg)
            self.tabs.setCurrentWidget(self.case_tab)
        self.log(f"loaded row as single run (hash {cfg.hash[:12]})")

    # -- menus --------------------------------------------------------------------------------------------------
    def _build_menus(self, dock: QDockWidget) -> None:
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        for text, key, slot in (
            ("Open case (.json)...", None, self.open_config),
            ("Save case (.json)...", None, self.save_config),
            (None, None, None),
            ("Open run (.npz)...", QKeySequence.StandardKey.Open, self.open_run),
            ("Save run (.npz)...", QKeySequence.StandardKey.Save, self.save_run),
            (None, None, None),
            ("Quit", QKeySequence.StandardKey.Quit, self.close),
        ):
            if text is None:
                fm.addSeparator()
                continue
            a = QAction(text, self)
            if key is not None:
                a.setShortcut(key)
            a.triggered.connect(slot)
            fm.addAction(a)
        vm = mb.addMenu("&View")
        grp = QActionGroup(self)
        self.theme_actions = {}
        for name in ("light", "dark"):
            a = QAction(f"{name.capitalize()} theme", self, checkable=True)
            a.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            grp.addAction(a)
            vm.addAction(a)
            self.theme_actions[name] = a
        vm.addSeparator()
        vm.addAction(dock.toggleViewAction())
        hm = mb.addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self.about)
        hm.addAction(a)

    def set_theme(self, name: str) -> None:
        apply_theme(QApplication.instance(), name)
        self.theme_actions[name].setChecked(True)
        self.case_tab._refresh()
        self.case_tab._draw_preview(self.case_tab.last_preview)
        self.run_tab._draw_forces()
        self.run_tab.viewer.redraw()
        self.campaign_tab.redraw_plots()
        self.surrogate_tab.redraw_plots()
        self.calib_tab.redraw_plots()
        self.robust_tab.redraw_plots()
        self.workbench_tab.redraw_plots()
        self.naca_tab.redraw_plots()

    # -- actions ------------------------------------------------------------------------------------------------
    def log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def start_run(self, cfg: RunConfig) -> None:
        if self.run_tab.start(cfg):
            self.tabs.setCurrentWidget(self.run_tab)

    def _ask(self, save: bool, caption: str, pattern: str, default_name: str = "") -> str:
        os.makedirs(DEFAULT_DIR, exist_ok=True)
        start = os.path.join(DEFAULT_DIR, default_name)
        if save:
            path, _ = QFileDialog.getSaveFileName(self, caption, start, pattern)
        else:
            path, _ = QFileDialog.getOpenFileName(self, caption, DEFAULT_DIR, pattern)
        return path

    def open_config(self) -> None:
        path = self._ask(False, "Open case", "Run configuration (*.json)")
        if path:
            self.load_config_file(path)

    def load_config_file(self, path: str) -> None:
        try:
            with open(path) as f:
                cfg = RunConfig.from_json(f.read())
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Open case", f"Cannot read {path}:\n{e}")
            return
        if cfg.case == "airfoil_channel":
            self.naca_tab.set_config(cfg)
            self.tabs.setCurrentWidget(self.naca_tab)
        else:
            self.case_tab.set_config(cfg)
            self.tabs.setCurrentWidget(self.case_tab)
        self.log(f"case loaded from {path}")

    def save_config(self) -> None:
        cfg = self.naca_tab.config() if self.tabs.currentWidget() is self.naca_tab else self.case_tab.config()
        path = self._ask(True, "Save case", "Run configuration (*.json)", f"case_{cfg.hash[:12]}.json")
        if path:
            with open(path, "w") as f:
                f.write(cfg.to_json())
            self.log(f"case saved to {path} (usable with: python -m ufe run {path})")

    def open_run(self) -> None:
        path = self._ask(False, "Open run", "ufe GUI run (*.npz)")
        if path:
            self.load_run_file(path)

    def load_run_file(self, path: str) -> None:
        try:
            b = be.RunBundle.load(path)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Open run", f"Cannot read {path}:\n{e}")
            return
        if b.config.case == "airfoil_channel":
            self.naca_tab.set_config(b.config)
            self.naca_tab.set_bundle(b)
            self.tabs.setCurrentWidget(self.naca_tab)
        else:
            self.run_tab.show_bundle(b)
            self.run_tab._set_status(b.status, "ok" if b.ok else "bad", f"loaded from {os.path.basename(path)}")
            self.tabs.setCurrentWidget(self.run_tab)
        self.log(f"run loaded from {path}")

    def save_run(self) -> None:
        b = self.naca_tab.bundle if self.tabs.currentWidget() is self.naca_tab else self.run_tab.bundle
        if b is None:
            QMessageBox.information(self, "Save run", "No run to save yet.")
            return
        path = self._ask(True, "Save run", "ufe GUI run (*.npz)", f"run_{b.config.hash[:12]}.npz")
        if path:
            path = b.save(path)
            self.log(f"run saved to {path}")

    def about(self) -> None:
        QMessageBox.about(self, "About", (
            f"<b>ufe GUI {ufe_gui.__version__}</b><br>Desktop front end of the owned 2D finite-element "
            "incompressible-flow solver <tt>ufe</tt> (P2/P1 Taylor-Hood, IPCS, Newton, SA-neg RANS; "
            "DFG cylinder and NACA 4-digit airfoil).<br>"
            "Runs execute in a separate process; the GUI only reads their results."))

    def closeEvent(self, ev) -> None:  # noqa: N802 - Qt override
        self.case_tab._debounce.stop()
        for th in list(self.case_tab._threads):
            th.wait(5000)
        self.run_tab.stop()
        self.campaign_tab.stop()
        self.surrogate_tab.stop()
        self.calib_tab.stop()
        self.robust_tab.stop()
        self.workbench_tab.stop()
        self.naca_tab.stop_run()
        super().closeEvent(ev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ufe-gui", description="Desktop GUI of the ufe flow solver")
    ap.add_argument("file", nargs="?", help="a case (.json) or a saved run (.npz) to open")
    ap.add_argument("--theme", choices=("auto", "light", "dark"), default="auto")
    a = ap.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme = ("dark" if detect_dark() else "light") if a.theme == "auto" else a.theme
    apply_theme(app, theme)
    win = MainWindow()
    win.theme_actions[theme].setChecked(True)
    if a.file:
        (win.load_run_file if a.file.endswith(".npz") else win.load_config_file)(a.file)
    win.show()
    return app.exec()

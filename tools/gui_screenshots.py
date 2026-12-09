"""Drive the GUI offscreen through a full session and save screenshots (also an end-to-end check).

    QT_QPA_PLATFORM=offscreen python tools/gui_screenshots.py --out docs/gui [--theme light] [--T 8]

Steps: Case tab (DFG 2D-2 mesh preview) -> steady run at Re = 45 with 3 eigenvalues (fields, eigenmode) -> an elliptic
obstacle preview -> unsteady DFG 2D-2 run on level0 (limit-cycle vorticity, force history).  Runs go through the GUI's
own run path (separate solver process), exactly as when a user presses Run.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from ufe_gui import backend as be  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402


def _spin(app, cond, timeout):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - t0 > timeout:
            raise TimeoutError("GUI did not reach the expected state")
    for _ in range(30):
        app.processEvents()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/gui")
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    ap.add_argument("--T", type=float, default=8.0, help="end time of the unsteady run")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    apply_theme(app, a.theme)
    w = MainWindow()
    w.theme_actions[a.theme].setChecked(True)
    w.resize(1500, 900)
    w.show()
    ct, rt = w.case_tab, w.run_tab

    def shot(name):
        p = os.path.join(a.out, f"{name}.png")
        w.grab().save(p)
        print("->", p, flush=True)

    _spin(app, lambda: ct.last_preview is not None, 120)
    shot("1_case_dfg2d2")

    # steady solve at Re = 45, just below the Hopf point (Re_c ~ 48.7): the leading eigenpair is the shedding mode
    ct.set_config(be.preset("dfg-2d1").replace(physics={"Ubar": 0.45}, outputs={"stability": 3}))
    ct.run_btn.click()
    _spin(app, lambda: not rt.running, 600)
    print(rt.status.text(), flush=True)
    rt.viewer.field.setCurrentText("|u|")
    shot("2_steady_speed")
    modes = [k for k in rt.viewer.views if k.startswith("eigenmode")]
    if modes:
        rt.viewer.field.setCurrentText(modes[0])
        shot("3_steady_eigenmode")

    # elliptic obstacle (morphed template mesh)
    ct.set_config(be.preset("dfg-2d2"))
    w.tabs.setCurrentWidget(ct)
    ct.last_preview = None
    ct.geom["aspect"].setValue(1.4)
    ct.geom["angle"].setValue(0.3)
    ct.geom["cy"].setValue(0.22)
    _spin(app, lambda: ct.last_preview is not None, 120)
    shot("4_case_ellipse")

    # unsteady DFG 2D-2
    ct.set_config(be.preset("dfg-2d2").replace(numerics={"T": a.T}, outputs={"t_avg": max(0.0, a.T - 3.0)}))
    ct.run_btn.click()
    t0 = time.time()
    _spin(app, lambda: rt.running and len(rt._live.get("t", [])) > 150 or not rt.running, 900)
    rt.views.setCurrentWidget(rt.forces)
    rt._draw_forces()
    _spin(app, lambda: True, 1)
    shot("5_unsteady_running")
    _spin(app, lambda: not rt.running, 1800)
    print(rt.status.text(), f"{time.time() - t0:.0f} s", flush=True)
    rt.viewer.field.setCurrentText("vorticity, limit cycle")
    rt.viewer.slider.setValue(4)
    shot("6_unsteady_vorticity_cycle")
    rt.viewer.field.setCurrentText("mean |u|")
    shot("7_unsteady_mean_speed")
    rt.views.setCurrentWidget(rt.forces)
    shot("8_unsteady_forces")
    if rt.bundle is not None:
        rt.bundle.save(os.path.join("runs", "gui", "dfg2d2_level0.npz"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

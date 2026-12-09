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


def capture_phase2(app, w: MainWindow, out_dir: str, n_samples: int = 32, workers: int = 2) -> None:
    ct, st = w.campaign_tab, w.surrogate_tab

    def shot(name: str) -> None:
        p = os.path.join(out_dir, f"{name}.png")
        w.grab().save(p)
        print("->", p, flush=True)

    # 1. Tab 3 Campaign: real steady level0 campaign (Ubar, nu, tilt; n=32)
    w.tabs.setCurrentWidget(ct)
    ct.model_kind.setCurrentIndex(ct.model_kind.findData("cylinder:steady"))
    ct.n_spin.setValue(n_samples)
    ct.workers_spin.setValue(workers)
    ct.chunk_spin.setValue(4)
    store_dir = os.path.join("runs", "gui_studies", f"screenshots_steady_{n_samples}")
    ct.store_edit.setText(store_dir)
    ct._custom_store = True
    ct.preview_design_btn.click()
    _spin(app, lambda: ct._last_preview is not None, 30)

    ct.strip.start_btn.click()
    # Capture mid-run screenshot once at least one chunk is done (or if already cached/done)
    _spin(app, lambda: (ct.running and ct._live_done >= 4) or not ct.running, 300)
    ct.right_tabs.setCurrentIndex(1)  # Scatter
    _spin(app, lambda: True, 1)
    shot("9_campaign_running")

    _spin(app, lambda: not ct.running, 600)
    ct.right_tabs.setCurrentIndex(2)  # Dataset table
    _spin(app, lambda: True, 1)
    shot("10_campaign_dataset")

    # Dark theme check for Tab 3
    w.set_theme("dark")
    ct.right_tabs.setCurrentIndex(1)
    _spin(app, lambda: True, 1)
    shot("11_campaign_dark")
    w.set_theme("light")

    # 2. Tab 4 Surrogates and sensitivity
    w.tabs.setCurrentWidget(st)
    st.gp_restarts.setValue(2)
    st.fit_scalar_btn.click()
    _spin(app, lambda: not st.running, 120)
    st.right_tabs.setCurrentIndex(0)  # CV & parity
    _spin(app, lambda: True, 1)
    shot("12_surrogate_cv_parity")

    st.right_tabs.setCurrentIndex(1)  # Slice explorer
    _spin(app, lambda: True, 1)
    shot("13_surrogate_slices")

    # GP Sobol + PCE Sobol side-by-side
    st.sobol_n.setValue(2048)
    st.sobol_boot.setValue(50)
    st.sobol_gp_btn.click()
    _spin(app, lambda: not st.running, 120)
    st.pce_degree.setValue(3)
    st.sobol_pce_btn.click()
    _spin(app, lambda: not st.running, 120)
    st.right_tabs.setCurrentIndex(3)  # Sensitivity
    st.sens_tabs.setCurrentIndex(0)   # Sobol
    _spin(app, lambda: True, 1)
    shot("14_sensitivity_sobol")

    # Field surrogate (vel) + Field Sobol map
    st.field_combo.setCurrentText("vel")
    st.field_rank.setValue(6)
    st.fit_field_btn.click()
    _spin(app, lambda: not st.running, 180)
    st.fsobol_n.setValue(512)
    st.fsobol_btn.click()
    _spin(app, lambda: not st.running, 180)
    st.right_tabs.setCurrentIndex(3)
    st.sens_tabs.setCurrentIndex(3)   # Field Sobol
    _spin(app, lambda: True, 1)
    shot("15_sensitivity_field_sobol")

    # Dark theme check for Tab 4
    w.set_theme("dark")
    st.right_tabs.setCurrentIndex(1)
    _spin(app, lambda: True, 1)
    shot("16_surrogate_dark")
    w.set_theme("light")


def capture_phase3(app, w: MainWindow, out_dir: str, n_samples: int = 32, workers: int = 2) -> None:
    ct, st, cal, rob = w.campaign_tab, w.surrogate_tab, w.calib_tab, w.robust_tab

    def shot(name: str) -> None:
        p = os.path.join(out_dir, f"{name}.png")
        w.grab().save(p)
        print("->", p, flush=True)

    # 1. Load cached steady level0 32-run campaign & fit GP for Tab 5 Calibration
    store_dir = os.path.join("runs", "gui_studies", f"screenshots_steady_{n_samples}")
    if not os.path.isfile(os.path.join(store_dir, "manifest.json")):
        capture_phase2(app, w, out_dir, n_samples=n_samples, workers=workers)
    else:
        ct.load_store_dir(store_dir)
        w.state.model_config = {"kind": "cylinder", "mode": "steady", "level": "level0", "stability": 0}
        w.tabs.setCurrentWidget(st)
        st.gp_restarts.setValue(2)
        st.fit_scalar_btn.click()
        _spin(app, lambda: not st.running, 120)

    # Tab 5 Calibration: level-1 synthetic truth + level-0 GP surrogate + tempered SMC
    w.tabs.setCurrentWidget(cal)
    cal.n_samples_spin.setValue(600)
    cal.strip.start_btn.click()
    _spin(app, lambda: not cal.running, 240)
    cal.right_tabs.setCurrentIndex(0)  # Corner plot
    _spin(app, lambda: True, 1)
    shot("17_calib_corner")

    cal.right_tabs.setCurrentIndex(2)  # Posterior predictive
    _spin(app, lambda: True, 1)
    shot("18_calib_ppc")

    w.set_theme("dark")
    cal.right_tabs.setCurrentIndex(0)
    _spin(app, lambda: True, 1)
    shot("19_calib_dark")
    w.set_theme("light")

    # 2. Tab 6 Robust optimisation: U6-I cylinder preset seeded with campaign/design_stability.csv
    ct.import_campaign_file(os.path.join("campaign", "design_stability.csv"))
    w.tabs.setCurrentWidget(rob)
    rob.source_combo.setCurrentIndex(rob.source_combo.findData("preset:u6i"))
    rob.n_xi_spin.setValue(64)
    rob.n_iter_spin.setValue(1)
    rob.batch_spin.setValue(2)
    rob.max_runs_spin.setValue(4)
    rob.workers_spin.setValue(workers)
    rob.strip.start_btn.click()
    _spin(app, lambda: not rob.running, 300)
    rob.right_tabs.setCurrentIndex(0)  # 2-D design map
    _spin(app, lambda: True, 1)
    shot("20_robust_design_map")

    # Verify robust vs nominal histograms (surrogate prediction; auto-titled "Surrogate prediction" by RobustTab)
    if rob.last_result is not None and rob.last_result.surrogates is not None and rob._last_prob_cfg is not None:
        from ufe_gui import backend_robust as br

        sprob = br.build_robust_problem(
            dict(rob._last_prob_cfg, source_kind="surrogate"), surrogate_map=rob.last_result.surrogates
        )
        xi_v = br.build_uncertain_sample(sprob, n=64, seed=101, law=rob._last_law)
        rob.last_verify = br.verify_robust_designs(sprob, rob.last_result.x_opt, rob.last_result.x_nom, xi_v, seed=101)
        rob._display_verify(rob.last_verify)
    rob.right_tabs.setCurrentIndex(2)  # Verification histograms
    _spin(app, lambda: True, 1)
    shot("21_robust_verify")

    w.set_theme("dark")
    rob.right_tabs.setCurrentIndex(0)
    _spin(app, lambda: True, 1)
    shot("22_robust_dark")
    w.set_theme("light")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/gui")
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    ap.add_argument("--T", type=float, default=8.0, help="end time of the unsteady run")
    ap.add_argument("--phase", default="all", choices=("1", "2", "3", "all"), help="which phase screenshots to capture")
    ap.add_argument("--n-campaign", type=int, default=32, help="samples for Phase 2 steady level0 campaign")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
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

    if a.phase in ("1", "all"):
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

    if a.phase in ("2", "all"):
        capture_phase2(app, w, a.out, n_samples=a.n_campaign, workers=a.workers)
    if a.phase in ("3", "all"):
        capture_phase3(app, w, a.out, n_samples=a.n_campaign, workers=a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Qt GUI offscreen tests for Tab 8 (NACA 4-digit + SA-neg).

Skipped cleanly when PySide6 or Qt system libraries are absent (set ``UFE_REQUIRE_GUI=1`` to make missing Qt an error).
"""

from __future__ import annotations

import math
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ImportError as e:
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(
        f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
        "(set UFE_REQUIRE_GUI=1 to make this an error)",
        allow_module_level=True,
    )

from ufe.runner import run  # noqa: E402
from ufe_gui import backend as be  # noqa: E402
from ufe_gui import backend_naca as bn  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.naca_tab import NacaTab  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a, "light")
    return a


@pytest.fixture
def win(app):
    w = MainWindow()
    w.show()
    yield w
    w.naca_tab.stop_run()
    w.run_tab.stop()
    w.close()


def test_naca_tab_present_and_presets_roundtrip(app, win):
    assert win.tabs.count() == 8
    assert isinstance(win.naca_tab, NacaTab)
    nt = win.naca_tab

    for key in bn.NACA_PRESET_LABELS:
        cfg = bn.naca_preset(key)
        nt.set_config(cfg)
        out = nt.config()
        assert out.case == "airfoil_channel"
        assert out.numerics.solver == cfg.numerics.solver
        assert out.turbulence.model == cfg.turbulence.model
        assert out.physics.nu == pytest.approx(cfg.physics.nu)

    # Custom geometry & SA closure edits roundtrip
    nt.set_config(bn.naca_preset("naca0012-sa"))
    nt.aoa_deg.setValue(6.5)
    nt.camber.setValue(0.02)
    nt.sa_spins["cb1"].setValue(0.140)
    c = nt.config()
    assert c.mesh.geometry["aoa"] == pytest.approx(math.radians(6.5), rel=1e-3)
    assert c.mesh.geometry["camber"] == pytest.approx(0.02)
    assert c.turbulence.constants["cb1"] == pytest.approx(0.140)


def test_naca_tab_mesh_preview_bundle_and_file_routing(app, win, tmp_path):
    nt = win.naca_tab
    cfg = bn.naca_preset("naca0012-steady")
    nt.set_config(cfg)
    nt.preview_mesh()
    assert nt.last_preview is not None and nt.last_preview.ok
    assert "OK:" in nt.mesh_status_lbl.text()

    # Load a real steady bundle & verify file load routing + theme redraw
    b = be.RunBundle.from_result(run(cfg))
    path = b.save(str(tmp_path / "naca_run.npz"))
    win.load_run_file(path)
    assert win.tabs.currentWidget() is nt
    assert nt.bundle is not None and nt.bundle.ok
    assert {"|u|", "pressure", "vorticity"} <= set(nt.views)

    cfg_path = tmp_path / "naca_case.json"
    cfg_path.write_text(bn.naca_preset("naca0012-sa").to_json())
    win.load_config_file(str(cfg_path))
    assert win.tabs.currentWidget() is nt
    assert nt.config().turbulence.model == "sa_neg"

    win.set_theme("dark")
    win.set_theme("light")

"""Light / dark themes: a Fusion palette for the widgets and matching Matplotlib colours for the canvases."""

from __future__ import annotations

from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

__all__ = ["THEMES", "apply_theme", "detect_dark", "plot_colors"]

THEMES = {
    "light": dict(window="#f4f4f4", base="#ffffff", alt="#ececec", text="#1b1b1b", button="#e6e6e6",
                  highlight="#2f6fb0", fig="#ffffff", axes="#ffffff", fg="#1b1b1b", grid="#d0d0d0",
                  ok="#1f7a1f", warn="#a35c00", bad="#b22222"),
    "dark": dict(window="#232629", base="#1b1d1f", alt="#2a2d30", text="#e6e6e6", button="#31363b",
                 highlight="#3d8ee6", fig="#1b1d1f", axes="#1b1d1f", fg="#e0e0e0", grid="#45494d",
                 ok="#6ccf6c", warn="#f0a640", bad="#ff6b6b"),
}


def detect_dark() -> bool:
    """True if the desktop asks for a dark colour scheme (Qt >= 6.5), else False."""
    try:
        from PySide6.QtCore import Qt

        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:  # noqa: BLE001 - older Qt or no platform integration
        return False


def apply_theme(app: QApplication, name: str) -> None:
    t = THEMES[name]
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: t["window"], QPalette.ColorRole.WindowText: t["text"],
        QPalette.ColorRole.Base: t["base"], QPalette.ColorRole.AlternateBase: t["alt"],
        QPalette.ColorRole.Text: t["text"], QPalette.ColorRole.Button: t["button"],
        QPalette.ColorRole.ButtonText: t["text"], QPalette.ColorRole.ToolTipBase: t["base"],
        QPalette.ColorRole.ToolTipText: t["text"], QPalette.ColorRole.Highlight: t["highlight"],
        QPalette.ColorRole.HighlightedText: "#ffffff", QPalette.ColorRole.PlaceholderText: t["grid"],
    }
    for role, col in roles.items():
        pal.setColor(role, QColor(col))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(t["grid"]))
    app.setPalette(pal)
    app.setProperty("ufe_theme", name)


def plot_colors(app: QApplication | None = None) -> dict[str, str]:
    app = app or QApplication.instance()
    name = app.property("ufe_theme") if app is not None else None
    return THEMES[name if name in THEMES else "light"]

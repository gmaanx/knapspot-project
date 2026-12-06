from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys


def _ensure_project_venv() -> None:
    if (
        sys.version_info >= (3, 10)
        and importlib.util.find_spec("PySide6") is not None
    ):
        return

    project_root = Path(__file__).resolve().parent
    candidates = [
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    ]
    current_exe = Path(sys.executable).resolve()
    for venv_python in candidates:
        if venv_python.exists() and venv_python.resolve() != current_exe:
            completed = subprocess.run(
                [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                check=False,
            )
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    _ensure_project_venv()

from PySide6.QtCore import QDir, Qt
from PySide6.QtWidgets import QApplication

from ui import theme as T
from ui.animations import configure_application_fonts, create_brand_window_icon
from ui.main_window import MainWindow


def _bind_windows_taskbar_appid() -> None:
    """Detach from python.exe's taskbar group so Windows 11 shows KnapSpot's icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "ueh.knapspot.studio.2"
        )
    except Exception:
        pass


def _load_stylesheet(app: QApplication) -> None:
    icons_dir = Path(__file__).resolve().parent / "ui" / "icons"
    QDir.addSearchPath("studioicons", str(icons_dir))
    # Pre-compile and cache both workspace stylesheets at startup
    T.get_stylesheet(0)
    T.get_stylesheet(1)
    T.get_topbar_stylesheet(0)
    T.get_topbar_stylesheet(1)
    app.setStyleSheet(T.get_stylesheet(0))


def create_application(
    argv: list[str] | None = None,
) -> tuple[QApplication, MainWindow]:
    _bind_windows_taskbar_appid()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("KnapSpot")
    app.setOrganizationName("UEH AI Lab")
    app.setStyle("Fusion")
    app.setWindowIcon(create_brand_window_icon())

    T.set_workspace_palette(0)
    T.apply_app_palette(app)
    configure_application_fonts(app)
    _load_stylesheet(app)

    window = MainWindow()
    return app, window


def main() -> int:
    app, window = create_application(sys.argv)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

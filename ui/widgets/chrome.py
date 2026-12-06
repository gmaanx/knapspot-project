"""Shared layout pieces: labels, hairlines, cards and the frameless dialog."""
from __future__ import annotations

import time

from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui import theme as T
from ui.animations import (
    SmoothTween,
    capture_frosted_backdrop,
    create_minimal_icon,
    paint_frosted_matte_shell,
    prefers_reduced_motion,
)


def label(text: str, role: str, parent: QWidget | None = None) -> QLabel:
    """A QLabel styled by one of the type roles defined in ``styles.qss``."""
    widget = QLabel(text, parent)
    widget.setObjectName(role)
    return widget


def hairline(parent: QWidget | None = None, vertical: bool = False) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("HairlineV" if vertical else "HairlineH")
    return line


def card(parent: QWidget | None = None) -> QFrame:
    frame = QFrame(parent)
    frame.setObjectName("Card")
    return frame


class _Scrim(QWidget):
    """Dims the window behind a modal so the dialog owns the user's focus."""

    def __init__(self, host: QWidget, radius: float, is_dark: bool = True) -> None:
        super().__init__(host)
        self._radius = radius
        self._is_dark = is_dark
        self.setGeometry(host.rect())
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), self._radius, self._radius)
        if self._is_dark:
            painter.fillPath(path, QColor(4, 7, 9, 150))
        else:
            painter.fillPath(path, QColor(18, 34, 22, 20))
        painter.end()


class StudioDialog(QDialog):
    """Frameless modal with the app's own chrome.

    Content goes into ``self.body``; actions go into ``self.footer`` (already
    right-aligned). The header doubles as the drag handle.
    """

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        width: int = 460,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setMinimumWidth(width)
        self._scrim: _Scrim | None = None
        self._fade: SmoothTween | None = None
        self._backdrop: QPixmap | None = None
        self._last_backdrop_perf: float = 0.0

        self._pal = T.palette_for(parent)
        T.bind_widget_palette(self, self._pal.index)
        qss = T.get_stylesheet(self._pal.index)
        if not self._pal.is_dark:
            qss += (
                "\nQDialog QLineEdit#Input {"
                " background-color: rgba(255, 255, 255, 145);"
                " border: 1px solid rgba(30, 56, 36, 36);"
                " }\n"
                "QDialog QLineEdit#Input:focus {"
                " background-color: rgba(255, 255, 255, 195);"
                " border: 1px solid #72C41B;"
                " }\n"
            )
        self.setStyleSheet(qss)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        header = QHBoxLayout()
        header.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        titles.addWidget(label(title, "DialogTitle", self))
        if subtitle:
            sub = label(subtitle, "Muted", self)
            sub.setWordWrap(True)
            titles.addWidget(sub)
        header.addLayout(titles, 1)

        close_btn = QPushButton(self)
        close_btn.setObjectName("WindowControl")
        close_btn.setIcon(create_minimal_icon("close", self._pal.muted, 14))
        close_btn.setFixedSize(28, 28)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close_btn.setToolTip("Đóng")
        close_btn.setAccessibleName("Đóng hộp thoại")
        close_btn.clicked.connect(self.reject)
        header.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        root.addLayout(self.body)

        self.footer = QHBoxLayout()
        self.footer.setSpacing(8)
        self.footer.addStretch(1)
        root.addLayout(self.footer)

    def _refresh_backdrop(self) -> None:
        host = self.parentWidget().window() if self.parentWidget() else None
        if host is None or not self.isVisible():
            return
        source = getattr(host, "_shell", host)
        local_tl = source.mapFromGlobal(self.mapToGlobal(QPoint(0, 0)))
        self._backdrop = capture_frosted_backdrop(
            source,
            QRect(local_tl.x(), local_tl.y(), self.width(), self.height()),
            blur_passes=3 if self._pal.is_dark else 2,
            downscale=2,
            is_dark=self._pal.is_dark,
            refract_radius=16.0,
        )
        self._last_backdrop_perf = time.perf_counter()

    def paintEvent(self, event) -> None:
        pal = self._pal
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1.0, 1.0, self.width() - 3.0, self.height() - 4.0)
        paint_frosted_matte_shell(
            painter,
            rect=rect,
            radius=16.0,
            pal=pal,
            backdrop=self._backdrop,
            tint_alpha_dark=152,
            tint_alpha_light=82,
        )
        painter.end()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        if self._scrim is not None and (time.perf_counter() - self._last_backdrop_perf) >= 0.016:
            self._refresh_backdrop()
            self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 64:
            handle = self.windowHandle()
            if handle is not None and handle.startSystemMove():
                event.accept()
                return
        super().mousePressEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        host = self.parentWidget().window() if self.parentWidget() else None
        if host is not None and self._scrim is None:
            self._refresh_backdrop()
            maximized = host.isMaximized()
            win_radius = T.RADIUS_WINDOW if self._pal.is_dark else 8.0
            self._scrim = _Scrim(
                host, 0.0 if maximized else win_radius, is_dark=self._pal.is_dark
            )
        if prefers_reduced_motion():
            return
        self.setWindowOpacity(0.0)
        fade = SmoothTween(self)
        fade.setDuration(T.MS_FAST)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(T.ease_out())
        fade.valueChanged.connect(lambda v: self.setWindowOpacity(float(v)))
        self._fade = fade
        fade.start()

    def done(self, result: int) -> None:
        if self._scrim is not None:
            self._scrim.deleteLater()
            self._scrim = None
        super().done(result)

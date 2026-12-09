from __future__ import annotations

import ctypes
import math
import random
import sys
import time

from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from services.spotify_service import is_spotify_configured
from ui import theme as T
from ui.animations import (
    BrandMarkWidget,
    FadeStackedWidget,
    InkBloomOverlay,
    NavRailButton,
    SmoothTween,
    StudioToast,
    StylizedWindowButton,
    apply_win32_window_icon,
    build_ink_bloom_paths,
    capture_frosted_backdrop,
    create_brand_window_icon,
    create_minimal_icon,
    lerp_color,
    make_ui_font,
    paint_frosted_matte_shell,
    prefers_reduced_motion,
)
from ui.tabs.benchmark_tab import BenchmarkTab
from ui.tabs.spotify_tab import SpotifyTab


class _ClickableStatusChip(QLabel):
    """Fixed-slot header status indicator (empty when idle, clickable while busy)."""

    clicked = Signal()

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)

    def set_busy_interactive(self, busy: bool) -> None:
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if busy
            else Qt.CursorShape.ArrowCursor
        )
        self.setToolTip("Bấm để dừng tác vụ đang chạy" if busy else "")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.text():
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _DraggableTopBar(QWidget):
    def __init__(self, window: "MainWindow", parent: QWidget) -> None:
        super().__init__(parent)
        self._window = window
        self._drag_offset: QPoint | None = None
        self.setFixedHeight(60)

    def _is_drag_surface(self, child: QWidget | None) -> bool:
        if isinstance(child, _ClickableStatusChip) and child.text():
            return False
        return child is None or isinstance(
            child, (QLabel, BrandMarkWidget, QFrame)
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if self._is_drag_surface(child):
                handle = self._window.windowHandle()
                if handle is not None and handle.startSystemMove():
                    event.accept()
                    return
                self._drag_offset = (
                    event.globalPosition().toPoint()
                    - self._window.frameGeometry().topLeft()
                )
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if (
            self._drag_offset is not None
            and event.buttons() & Qt.MouseButton.LeftButton
            and not self._window.isMaximized()
        ):
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if self._is_drag_surface(child):
                self._window.toggle_maximize_restore(event.globalPosition())
                event.accept()
                return
        super().mouseDoubleClickEvent(event)


class _NavPodFlyout(QWidget):
    """Translucent frosted matte command drawer that unfurls from LeftNavRail on dwell hover."""

    EXPANDED_WIDTH = 204

    def __init__(self, host: QWidget) -> None:
        super().__init__(host)
        self.setMouseTracking(True)
        self._pod: QFrame | None = None
        self._buttons: list[NavRailButton] = []
        self._backdrop: QPixmap | None = None
        self._progress = 0.0
        self._hovered_idx = -1
        self._target_open = False

        self._f_label = make_ui_font(12, QFont.Weight.DemiBold)
        self._f_sub = make_ui_font(10.5, QFont.Weight.Medium)

        self._anim = SmoothTween(self)
        self._anim.setDuration(185)
        self._anim.setEasingCurve(T.ease_out())
        self._anim.valueChanged.connect(self._on_anim_step)
        self._anim.finished.connect(self._on_anim_done)

        self._close_timer = QTimer(self)
        self._close_timer.setSingleShot(True)
        self._close_timer.setInterval(110)
        self._close_timer.timeout.connect(self._check_pointer_and_close)
        self.hide()

    def open_for_pod(self, pod: QFrame, buttons: list[NavRailButton]) -> None:
        host = self.parentWidget()
        if host is None or not pod.isVisible():
            return
        self._close_timer.stop()
        switching_pod = self._pod is not pod and self.isVisible()
        self._pod = pod
        self._buttons = list(buttons)
        self._target_open = True
        if switching_pod:
            self._progress = 0.25

        # Capture & Gaussian-blur live background region for true frosted matte look
        was_vis = self.isVisible()
        if was_vis:
            self.hide()
        top_left = pod.mapTo(host, QPoint(0, 0))
        cur_dark = T.palette_for(self).is_dark
        self._backdrop = capture_frosted_backdrop(
            host,
            QRect(top_left.x(), top_left.y(), self.EXPANDED_WIDTH + 6, pod.height() + 6),
            blur_passes=3 if cur_dark else 2,
            downscale=2,
            is_dark=cur_dark,
            exclude_widget=pod,
            refract_radius=24.0,
        )

        self._sync_geometry()
        self._update_hovered_from_cursor()
        self.show()
        self.raise_()

        self._anim.stop()
        if prefers_reduced_motion():
            self._progress = 1.0
            self._sync_geometry()
            self.update()
        else:
            self._anim.setDuration(185)
            self._anim.setStartValue(self._progress)
            self._anim.setEndValue(1.0)
            self._anim.start()

    def schedule_close_check(self) -> None:
        if self.isVisible():
            self._close_timer.start()

    def collapse_immediately(self) -> None:
        self._close_timer.stop()
        self._anim.stop()
        self._target_open = False
        self._progress = 0.0
        self._hovered_idx = -1
        self._backdrop = None
        self.hide()

    @Slot()
    def _check_pointer_and_close(self) -> None:
        if not self.isVisible() or self._pod is None:
            return
        gpos = QCursor.pos()
        in_self = self.rect().contains(self.mapFromGlobal(gpos))
        in_pod = self._pod.rect().contains(self._pod.mapFromGlobal(gpos))
        if in_self or in_pod:
            return
        self._target_open = False
        self._hovered_idx = -1
        self._anim.stop()
        if prefers_reduced_motion():
            self._progress = 0.0
            self.hide()
        else:
            self._anim.setDuration(145)
            self._anim.setStartValue(self._progress)
            self._anim.setEndValue(0.0)
            self._anim.start()

    def _sync_geometry(self) -> None:
        host = self.parentWidget()
        if host is None or self._pod is None:
            return
        top_left = self._pod.mapTo(host, QPoint(0, 0))
        base_w = self._pod.width()
        cur_w = base_w + int(round((self.EXPANDED_WIDTH - base_w) * self._progress))
        self.setGeometry(top_left.x(), top_left.y(), cur_w + 3, self._pod.height() + 4)

    @Slot(object)
    def _on_anim_step(self, val: object) -> None:
        self._progress = float(val)
        self._sync_geometry()
        self.update()

    @Slot()
    def _on_anim_done(self) -> None:
        if not self._target_open and self._progress <= 0.01:
            self._backdrop = None
            self.hide()

    def _row_index_at(self, y: float) -> int:
        for idx, btn in enumerate(self._buttons):
            if btn.y() - 2 <= y <= btn.y() + btn.height() + 2:
                return idx
        return -1

    def _update_hovered_from_cursor(self) -> None:
        local = self.mapFromGlobal(QCursor.pos())
        idx = self._row_index_at(float(local.y())) if self.rect().contains(local) else -1
        if idx != self._hovered_idx:
            self._hovered_idx = idx
            btn_enabled = 0 <= idx < len(self._buttons) and self._buttons[idx].isEnabled()
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if btn_enabled
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def enterEvent(self, event) -> None:
        self._close_timer.stop()
        self._update_hovered_from_cursor()
        super().enterEvent(event)

    def mouseMoveEvent(self, event) -> None:
        self._update_hovered_from_cursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered_idx = -1
        self.unsetCursor()
        self.update()
        self.schedule_close_check()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._row_index_at(event.position().y())
            if 0 <= idx < len(self._buttons):
                btn = self._buttons[idx]
                if btn.isEnabled():
                    btn.last_press_global = btn.center_global()
                    self.collapse_immediately()
                    btn.click()
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        if self._pod is None:
            return
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, float(self.width()) - 3.5, float(self.height()) - 4.5)
        shell_path = paint_frosted_matte_shell(
            painter,
            rect=rect,
            radius=24.0,
            pal=pal,
            backdrop=self._backdrop,
            tint_alpha_dark=154,
            tint_alpha_light=56,
        )

        painter.save()
        painter.setClipPath(shell_path)

        text_alpha = max(0.0, min(1.0, (self._progress - 0.18) / 0.82))

        for idx, btn in enumerate(self._buttons):
            enabled = btn.isEnabled()
            hovered = (idx == self._hovered_idx) and enabled
            by = float(btn.y())
            bh = float(btn.height())
            bx = float(btn.x())
            bw = float(btn.width())

            row_rect = QRectF(bx, by, max(bw, rect.width() - bx * 2.0), bh)
            if hovered and not btn.is_active_orb:
                r_path = QPainterPath()
                r_path.addRoundedRect(row_rect.adjusted(2.0, 2.0, -2.0, -2.0), 17.0, 17.0)
                if btn.is_danger_orb:
                    painter.fillPath(r_path, QColor(239, 75, 70, 34))
                elif pal.is_dark:
                    painter.fillPath(r_path, QColor(255, 255, 255, 18))
                else:
                    painter.fillPath(r_path, QColor(255, 255, 255, 88))
                    painter.fillPath(r_path, QColor(144, 222, 47, 36))
                    painter.setPen(QPen(QColor(255, 255, 255, 215), 1.0))
                    painter.drawPath(r_path)

            painter.save()
            if not enabled:
                painter.setOpacity(0.42)

            orb_rect = QRectF(bx + 3.0, by + 3.0, bw - 6.0, bh - 6.0)
            orb_p = QPainterPath()
            orb_p.addEllipse(orb_rect)
            if btn.is_active_orb:
                orb_fill = QColor(pal.accent if pal.is_dark else "#111813")
                ico_hex = pal.accent_ink if pal.is_dark else "#FFFFFF"
                painter.fillPath(orb_p, orb_fill)
            elif btn.is_warning_orb:
                w_bg = QColor(T.WARNING)
                w_bg.setAlpha(52)
                painter.fillPath(orb_p, w_bg)
                ico_hex = T.WARNING
            else:
                if btn.is_danger_orb and hovered:
                    ico_hex = T.DANGER
                else:
                    ico_hex = pal.text if hovered else pal.muted

            ico = create_minimal_icon(btn.glyph, ico_hex, 16)
            painter.drawPixmap(
                int(bx + bw / 2.0 - 8.0),
                int(by + bh / 2.0 - 8.0),
                ico.pixmap(16, 16),
            )

            if text_alpha > 0.02 and rect.width() > 64:
                painter.setOpacity(painter.opacity() * text_alpha)
                tx = bx + bw + 8.0
                tw = max(10.0, rect.right() - tx - 14.0)
                if btn.is_danger_orb and hovered:
                    lbl_c = QColor(T.DANGER)
                elif btn.is_warning_orb:
                    lbl_c = QColor(T.WARNING)
                elif btn.is_active_orb:
                    lbl_c = QColor(pal.accent_text if pal.is_dark else pal.text)
                else:
                    lbl_c = QColor(pal.text if hovered else pal.text_soft)

                painter.setFont(self._f_label)
                painter.setPen(lbl_c)
                if btn.sub_hint:
                    top_r = QRectF(tx, by + 3.0, tw, 17.0)
                    bot_r = QRectF(tx, by + 19.5, tw, 14.0)
                    painter.drawText(
                        top_r,
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        painter.fontMetrics().elidedText(
                            btn.label_text, Qt.TextElideMode.ElideRight, int(tw)
                        ),
                    )
                    painter.setFont(self._f_sub)
                    painter.setPen(QColor(pal.muted))
                    painter.drawText(
                        bot_r,
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        painter.fontMetrics().elidedText(
                            btn.sub_hint, Qt.TextElideMode.ElideRight, int(tw)
                        ),
                    )
                else:
                    lbl_r = QRectF(tx, by, tw, bh)
                    painter.drawText(
                        lbl_r,
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        painter.fontMetrics().elidedText(
                            btn.label_text, Qt.TextElideMode.ElideRight, int(tw)
                        ),
                    )
            painter.restore()

        painter.restore()
        painter.end()


class _LeftNavRail(QWidget):
    """Dashboard V14 slim floating vertical icon navbar with dwell-hover label drawer."""

    workspace_requested = Signal(int, QPointF)
    params_requested = Signal()
    open_data_requested = Signal()
    export_requested = Signal()
    run_requested = Signal()
    exit_requested = Signal(QPointF)
    dwell_pod_triggered = Signal(object, object)  # (QFrame, list[NavRailButton])
    pod_pointer_left = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedWidth(T.NAV_RAIL_WIDTH)
        T.bind_widget_palette(self, None, dynamic=True)
        self._pending_pod: QFrame | None = None

        self._dwell_timer = QTimer(self)
        self._dwell_timer.setSingleShot(True)
        self._dwell_timer.setInterval(260)
        self._dwell_timer.timeout.connect(self._on_dwell_timeout)

        col = QVBoxLayout(self)
        col.setContentsMargins(6, 6, 0, 18)
        col.setSpacing(12)

        # Main Studio Navigation & Quick Tools Pod
        self._nav_pod = self._make_pod()
        nav_lay = QVBoxLayout(self._nav_pod)
        nav_lay.setContentsMargins(4, 6, 4, 6)
        nav_lay.setSpacing(5)

        self._bench_nav_btn = NavRailButton(
            "bench", "Đối sánh thuật toán", active=True, parent=self._nav_pod
        )
        self._bench_nav_btn.clicked_at.connect(
            lambda pt: self.workspace_requested.emit(0, pt)
        )
        nav_lay.addWidget(self._bench_nav_btn)

        self._spotify_nav_btn = NavRailButton(
            "music", "Spotify Time-Boxer", active=False, parent=self._nav_pod
        )
        self._spotify_nav_btn.clicked_at.connect(
            lambda pt: self.workspace_requested.emit(1, pt)
        )
        nav_lay.addWidget(self._spotify_nav_btn)

        self._params_nav_btn = NavRailButton(
            "sliders", "Siêu tham số", parent=self._nav_pod
        )
        self._params_nav_btn.clicked.connect(self.params_requested.emit)
        nav_lay.addWidget(self._params_nav_btn)

        self._folder_nav_btn = NavRailButton(
            "folder", "Đổi nguồn dữ liệu", parent=self._nav_pod
        )
        self._folder_nav_btn.clicked.connect(self.open_data_requested.emit)
        nav_lay.addWidget(self._folder_nav_btn)

        self._export_nav_btn = NavRailButton(
            "export", "Xuất kết quả CSV", parent=self._nav_pod
        )
        self._export_nav_btn.clicked.connect(self.export_requested.emit)
        nav_lay.addWidget(self._export_nav_btn)
        col.addWidget(self._nav_pod, 0, Qt.AlignmentFlag.AlignHCenter)

        col.addStretch(1)

        # Bottom Pod: Quick Run & Stylized Power Close
        self._bottom_pod = self._make_pod()
        bot_lay = QVBoxLayout(self._bottom_pod)
        bot_lay.setContentsMargins(4, 5, 4, 5)
        bot_lay.setSpacing(4)

        self._run_nav_btn = NavRailButton(
            "play", "Chạy thực nghiệm", parent=self._bottom_pod
        )
        self._run_nav_btn.clicked.connect(self.run_requested.emit)
        bot_lay.addWidget(self._run_nav_btn)

        self._exit_nav_btn = NavRailButton(
            "power", "Đóng ứng dụng", danger=True, parent=self._bottom_pod
        )
        self._exit_nav_btn.clicked_at.connect(self.exit_requested.emit)
        bot_lay.addWidget(self._exit_nav_btn)
        col.addWidget(self._bottom_pod, 0, Qt.AlignmentFlag.AlignHCenter)

        self._top_buttons = [
            self._bench_nav_btn,
            self._spotify_nav_btn,
            self._params_nav_btn,
            self._folder_nav_btn,
            self._export_nav_btn,
        ]
        self._bot_buttons = [self._run_nav_btn, self._exit_nav_btn]

        for pod in (self._nav_pod, self._bottom_pod):
            pod.installEventFilter(self)
        for btn in (*self._top_buttons, *self._bot_buttons):
            btn.hovered_changed.connect(
                lambda entered, p=btn.parentWidget(): self._on_pod_hover(p, entered)
            )

    def _make_pod(self) -> QFrame:
        pod = QFrame(self)
        pod.setObjectName("RailPod")
        pod.setFixedWidth(48)
        return pod

    def eventFilter(self, watched, event) -> bool:
        if watched in (self._nav_pod, self._bottom_pod):
            if event.type() == QEvent.Type.Enter:
                self._on_pod_hover(watched, True)
            elif event.type() == QEvent.Type.Leave:
                self._on_pod_hover(watched, False)
        return super().eventFilter(watched, event)

    def _on_pod_hover(self, pod: QWidget | None, entered: bool) -> None:
        if not isinstance(pod, QFrame):
            return
        if entered:
            self._pending_pod = pod
            self._dwell_timer.start()
        else:
            gpos = QCursor.pos()
            if not pod.rect().contains(pod.mapFromGlobal(gpos)):
                if self._pending_pod is pod:
                    self._dwell_timer.stop()
                    self._pending_pod = None
                self.pod_pointer_left.emit()

    @Slot()
    def _on_dwell_timeout(self) -> None:
        pod = self._pending_pod
        if pod is None or not pod.isVisible():
            return
        gpos = QCursor.pos()
        if not pod.rect().contains(pod.mapFromGlobal(gpos)):
            return
        btns = self._top_buttons if pod is self._nav_pod else self._bot_buttons
        self.dwell_pod_triggered.emit(pod, btns)

    def sync_context_details(
        self,
        tab_index: int,
        busy: bool,
        can_export: bool,
        dataset_kind: str,
        spotify_connected: bool,
    ) -> None:
        if tab_index == 0:
            self._params_nav_btn.set_meta("Siêu tham số", "")
            self._params_nav_btn.setEnabled(not busy)
            next_src = (
                "Chuyển sang kho nhạc"
                if dataset_kind == "synthetic"
                else "Chuyển sang dữ liệu sinh"
            )
            self._folder_nav_btn.set_meta("Đổi nguồn dữ liệu", "", sub_hint=next_src)
            self._folder_nav_btn.setEnabled(not busy)
            self._export_nav_btn.set_meta(
                "Xuất bảng CSV",
                "",
                sub_hint="" if can_export else "Chạy thực nghiệm trước",
            )
            self._export_nav_btn.setEnabled(can_export)
            if busy:
                self._run_nav_btn.set_meta(
                    "Dừng thực nghiệm", "", glyph="stop", warning=True
                )
            else:
                self._run_nav_btn.set_meta(
                    "Chạy thực nghiệm", "", glyph="play", warning=False
                )
        else:
            self._params_nav_btn.set_meta(
                "Kết nối Spotify",
                "",
                sub_hint="Đã liên kết Client ID" if spotify_connected else "Chưa liên kết API",
            )
            self._params_nav_btn.setEnabled(True)
            self._folder_nav_btn.set_meta("Mở tệp CSV nhạc", "")
            self._folder_nav_btn.setEnabled(not busy)
            self._export_nav_btn.set_meta(
                "Xuất playlist CSV",
                "",
                sub_hint="" if can_export else "Xếp playlist trước",
            )
            self._export_nav_btn.setEnabled(can_export)
            if busy:
                self._run_nav_btn.set_meta(
                    "Dừng tác vụ", "", glyph="stop", warning=True
                )
            else:
                self._run_nav_btn.set_meta(
                    "Xếp playlist ngay", "", glyph="play", warning=False
                )

    def workspace_button_center_global(self, index: int) -> QPointF:
        btn = self._bench_nav_btn if index == 0 else self._spotify_nav_btn
        return btn.center_global()

    def exit_button_center_global(self) -> QPointF:
        return self._exit_nav_btn.center_global()

    def sync_active_workspace(self, index: int) -> None:
        self._bench_nav_btn.set_active(index == 0)
        self._spotify_nav_btn.set_active(index == 1)
        for pod in self.findChildren(QWidget):
            pod.update()
        self.update()


class _WindowShell(QWidget):
    """Frameless translucent window shell supporting Center-Launch & Close-Origin Liquid Portals."""

    _RESIZE_MARGIN = 6
    portal_finished = Signal(str)

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self.setMouseTracking(True)

        self._portal_mode: str | None = None  # None | "launch" | "close"
        self._portal_pixmap: QPixmap | None = None
        self._desktop_backdrop: QPixmap | None = None
        self._virtual_alpha_mode = False
        self._portal_origin = QPointF(0.0, 0.0)
        self._portal_progress = 0.0
        self._portal_seeds: tuple[float, ...] = (0.5, 1.7, 0.3, 2.4, 4.1, 1.1, 3.6, 5.2)

        self._portal_anim = SmoothTween(self)
        self._portal_anim.setStartValue(0.0)
        self._portal_anim.setEndValue(1.0)
        self._portal_anim.setEasingCurve(T.ease_ink())
        self._portal_anim.valueChanged.connect(self._on_portal_step)
        self._portal_anim.finished.connect(self._on_portal_done)

    @property
    def in_portal(self) -> bool:
        return self._portal_mode is not None

    def arm_launch_blank(self) -> None:
        self._portal_mode = "launch_arm"
        self._portal_progress = 0.0

    def start_portal(
        self,
        mode: str,
        pixmap: QPixmap,
        origin: QPointF,
        duration_ms: int,
    ) -> None:
        self._portal_anim.stop()
        rng = random.Random(time.perf_counter_ns() & 0xFFFFFFFF)
        self._portal_seeds = tuple(rng.uniform(0.0, math.tau) for _ in range(8))
        self._portal_mode = mode
        self._portal_pixmap = pixmap
        self._portal_origin = origin
        self._portal_progress = 0.0
        self._portal_anim.setDuration(duration_ms)
        self._portal_anim.start()
        self.update()

    def set_virtual_portal(
        self,
        mode: str | None,
        pixmap: QPixmap | None = None,
        origin: QPointF | None = None,
        progress: float = 0.0,
        seeds: tuple[float, ...] | None = None,
    ) -> None:
        self._portal_anim.stop()
        self._virtual_alpha_mode = mode is not None
        self._portal_mode = mode
        self._portal_pixmap = pixmap
        if origin is not None:
            self._portal_origin = origin
        if seeds is not None:
            self._portal_seeds = seeds
        self._portal_progress = max(0.0, min(1.0, float(progress)))
        self.update()

    @Slot(object)
    def _on_portal_step(self, val: object) -> None:
        self._portal_progress = float(val)
        self.update()

    @Slot()
    def _on_portal_done(self) -> None:
        finished_mode = self._portal_mode or ""
        if finished_mode == "launch":
            self._portal_mode = None
            self._portal_pixmap = None
        self.update()
        self.portal_finished.emit(finished_mode)

    def render_clean_snapshot(self) -> QPixmap:
        """Render the live window shell cleanly into an HiDPI QPixmap without touching overlays."""
        dpr = max(1.0, self.devicePixelRatioF())
        w = max(1, self.width())
        h = max(1, self.height())
        pix = QPixmap(
            max(1, int(round(w * dpr))),
            max(1, int(round(h * dpr))),
        )
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)

        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, float(w) - 1.0, float(h) - 1.0)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, QColor(T.BG_TOP))
        grad.setColorAt(1.0, QColor(T.BG_BOTTOM))
        p.fillRect(QRectF(0.0, 0.0, float(w), float(h)), grad)

        host = getattr(self._window, "_chrome_host", None)
        if host is not None:
            flyout = getattr(self._window, "_nav_flyout", None)
            was_fly = flyout.isVisible() if flyout is not None else False
            if was_fly and flyout is not None:
                flyout.hide()
            host.render(
                p,
                host.pos(),
                host.rect(),
                QWidget.RenderFlag.DrawChildren,
            )
            if was_fly and flyout is not None:
                flyout.show()
                flyout.raise_()

        if not self._window.isMaximized():
            win_path = QPainterPath()
            win_path.addRoundedRect(rect, 8.0, 8.0)
            p.setPen(QPen(QColor(T.LINE_STRONG), 1.0))
            p.drawPath(win_path)
        p.end()
        return pix

    def _hit_edges(self, pos: QPoint) -> Qt.Edge:
        if self._window.isMaximized() or self.in_portal:
            return Qt.Edge(0)
        m = self._RESIZE_MARGIN
        w = self.width()
        h = self.height()
        edges = Qt.Edge(0)
        if pos.x() <= m:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= w - m:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= m:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= h - m:
            edges |= Qt.Edge.BottomEdge
        return edges

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self._window, "_ink_overlay"):
            self._window._ink_overlay.setGeometry(self.rect())

    def mouseMoveEvent(self, event) -> None:
        edges = self._hit_edges(event.position().toPoint())
        if edges in (
            Qt.Edge.LeftEdge | Qt.Edge.TopEdge,
            Qt.Edge.RightEdge | Qt.Edge.BottomEdge,
        ):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif edges in (
            Qt.Edge.RightEdge | Qt.Edge.TopEdge,
            Qt.Edge.LeftEdge | Qt.Edge.BottomEdge,
        ):
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._hit_edges(event.position().toPoint())
            handle = self._window.windowHandle()
            if edges and handle is not None:
                handle.startSystemResize(edges)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._portal_mode == "launch_arm":
            if self._desktop_backdrop is not None:
                painter.drawPixmap(0, 0, self._desktop_backdrop)
            else:
                painter.fillRect(self.rect(), QColor(T.BG_TOP))
            painter.end()
            return

        radius = 0.0 if self._window.isMaximized() else 8.0
        rect = QRectF(
            0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0
        )
        win_path = QPainterPath()
        win_path.addRoundedRect(rect, radius, radius)
        use_backdrop = (
            self._desktop_backdrop is not None and not self._virtual_alpha_mode
        )

        if self._portal_mode == "launch" and self._portal_pixmap is not None:
            p = self._portal_progress
            if use_backdrop:
                painter.drawPixmap(0, 0, self._desktop_backdrop)
            if p <= 0.002:
                painter.end()
                return
            painter.setClipPath(win_path)
            halo_p, inner_p = build_ink_bloom_paths(
                bounds=rect,
                origin=self._portal_origin,
                progress=p,
                seeds=self._portal_seeds,
            )
            fade = max(0.0, min(1.0, (1.0 - p) * 3.2))
            if fade > 0.01 and not halo_p.isEmpty():
                r, g, b = T.LIME_RGB
                painter.fillPath(halo_p, QColor(r, g, b, int(round(62 * fade))))
            if not inner_p.isEmpty():
                painter.save()
                painter.setClipPath(inner_p, Qt.ClipOperation.IntersectClip)
                painter.drawPixmap(0, 0, self._portal_pixmap)
                painter.restore()
                if fade > 0.01:
                    r, g, b = T.LIME_RGB
                    painter.setPen(
                        QPen(QColor(r, g, b, int(round(165 * fade))), 1.6)
                    )
                    painter.drawPath(inner_p)
            painter.end()
            return

        if self._portal_mode == "close" and self._portal_pixmap is not None:
            p = self._portal_progress
            if p >= 0.998:
                if use_backdrop:
                    painter.drawPixmap(0, 0, self._desktop_backdrop)
                painter.end()
                return
            painter.setClipPath(win_path)
            painter.drawPixmap(0, 0, self._portal_pixmap)

            halo_p, inner_p = build_ink_bloom_paths(
                bounds=rect,
                origin=self._portal_origin,
                progress=p,
                seeds=self._portal_seeds,
            )
            fade = max(0.0, min(1.0, (1.0 - p) * 3.2))
            if fade > 0.01 and not halo_p.isEmpty():
                painter.fillPath(
                    halo_p, QColor(12, 20, 15, int(round(95 * fade)))
                )
            if not inner_p.isEmpty():
                painter.save()
                if use_backdrop:
                    painter.setClipPath(inner_p, Qt.ClipOperation.IntersectClip)
                    painter.drawPixmap(0, 0, self._desktop_backdrop)
                else:
                    painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_DestinationOut
                    )
                    painter.fillPath(inner_p, QColor(0, 0, 0, 255))
                painter.restore()

                if fade > 0.01:
                    painter.setPen(
                        QPen(QColor(239, 75, 70, int(round(175 * fade))), 1.5)
                    )
                    painter.drawPath(inner_p)
            painter.end()
            return

        # Standard GPU-composited opaque shell background (no full-window dirty rect per tick -> 165 FPS!)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0.0, QColor(T.BG_TOP))
        gradient.setColorAt(1.0, QColor(T.BG_BOTTOM))
        painter.fillRect(self.rect(), gradient)

        if not self._window.isMaximized():
            painter.setPen(QPen(QColor(T.LINE_STRONG), 1.0))
            painter.drawPath(win_path)
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("KnapSpot")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        )
        # Hardware DWM Direct Composition (165+ FPS) instead of slow CPU WS_EX_LAYERED!
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.resize(1380, 860)
        self.setMinimumSize(1200, 700)
        self.setWindowIcon(create_brand_window_icon(32))

        self._current_tab_index = 0
        self._launch_played = False
        self._close_portal_done = False
        self._close_origin_local: QPointF | None = None
        self._saved_normal_geom: QRect | None = None
        self._desktop_backdrop_avail: QPixmap | None = None
        self._pre_max_avail: QRect | None = None
        self._last_restore_finish_perf: float = 0.0
        self._window_morph_active = False
        self._win_buttons: list[StylizedWindowButton] = []

        self._center_on_primary_screen()
        self._build_ui()
        self._bind_shortcuts()
        self._sync_header_state()

    def _center_on_primary_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = min(self.width(), avail.width() - 20)
        h = min(self.height(), avail.height() - 20)
        self.resize(w, h)
        x = avail.left() + max(0, (avail.width() - self.width()) // 2)
        y = avail.top() + max(0, (avail.height() - self.height()) // 2)
        self.move(x, y)

    def _build_ui(self) -> None:
        self._shell = _WindowShell(self)
        T.bind_widget_palette(self._shell, None, dynamic=True)
        self._shell.portal_finished.connect(self._on_portal_finished)
        self.setCentralWidget(self._shell)

        shell_root = QVBoxLayout(self._shell)
        shell_root.setContentsMargins(1, 1, 1, 1)
        shell_root.setSpacing(0)

        # Wrap all live chrome inside _chrome_host so Launch/Close portals can hide/show cleanly
        self._chrome_host = QWidget(self._shell)
        T.bind_widget_palette(self._chrome_host, None, dynamic=True)
        self._chrome_host.setStyleSheet(T.get_topbar_stylesheet(0))
        host_lay = QVBoxLayout(self._chrome_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.setSpacing(0)

        self._top_bar = _DraggableTopBar(self, self._chrome_host)
        self._top_bar.setFixedHeight(46)
        T.bind_widget_palette(self._top_bar, None, dynamic=True)
        bar = QHBoxLayout(self._top_bar)
        bar.setContentsMargins(28, 8, 16, 4)
        bar.setSpacing(12)

        # Left brand mark centered over LeftNavRail (x=40) + KnapSpot wordmark
        brand_wrap = QWidget(self._top_bar)
        brand_wrap.setFixedHeight(32)
        brand_row = QHBoxLayout(brand_wrap)
        brand_row.setContentsMargins(0, 0, 8, 0)
        brand_row.setSpacing(10)

        self._brand = BrandMarkWidget(size=24, parent=brand_wrap)
        brand_row.addWidget(self._brand)

        title = QLabel("KnapSpot", brand_wrap)
        title.setObjectName("BrandTitle")
        brand_row.addWidget(title)
        bar.addWidget(brand_wrap, 0, Qt.AlignmentFlag.AlignVCenter)
        bar.addStretch(1)

        # Right shortcut/status slot + Minimize & Maximize aligned flush with Bento right edge
        right_wrap = QWidget(self._top_bar)
        right_wrap.setFixedHeight(32)
        right_row = QHBoxLayout(right_wrap)
        right_row.setContentsMargins(0, 0, 0, 0)
        right_row.setSpacing(4)

        self._last_busy_state: bool | None = None
        self._status_chip = _ClickableStatusChip("", right_wrap)
        self._status_chip.setObjectName("StatusChip")
        self._status_chip.setFont(make_ui_font(11, QFont.Weight.DemiBold))
        self._status_chip.setFixedSize(136, 28)
        self._status_chip.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._status_chip.clicked.connect(self._trigger_active_run)
        right_row.addWidget(self._status_chip)
        right_row.addSpacing(8)

        self._min_btn = StylizedWindowButton("minimize", "Thu nhỏ", right_wrap)
        self._min_btn.clicked_at.connect(self._request_minimize_from_global)
        right_row.addWidget(self._min_btn)

        self._maximize_btn = StylizedWindowButton(
            "maximize", "Phóng to / Khôi phục", right_wrap
        )
        self._maximize_btn.clicked_at.connect(self.toggle_maximize_restore)
        right_row.addWidget(self._maximize_btn)

        self._win_buttons = [self._min_btn, self._maximize_btn]
        bar.addWidget(right_wrap, 0, Qt.AlignmentFlag.AlignVCenter)
        host_lay.addWidget(self._top_bar)

        # Lower body: Left Floating Icon Navbar Rail + Main Bento Workspace Stack
        body_row = QHBoxLayout()
        body_row.setContentsMargins(8, 0, 0, 0)
        body_row.setSpacing(6)

        self._nav_rail = _LeftNavRail(self._chrome_host)
        self._nav_rail.workspace_requested.connect(self._on_switcher_clicked)
        self._nav_rail.params_requested.connect(self._trigger_active_params)
        self._nav_rail.open_data_requested.connect(self._trigger_active_data)
        self._nav_rail.export_requested.connect(self._trigger_active_export)
        self._nav_rail.run_requested.connect(self._trigger_active_run)
        self._nav_rail.exit_requested.connect(self._request_close_from_global)
        body_row.addWidget(self._nav_rail)

        self._stack = FadeStackedWidget(self._chrome_host)
        self._benchmark_tab = BenchmarkTab(self._stack)
        self._spotify_tab = SpotifyTab(self._stack)
        self._benchmark_tab.set_external_tracks_provider(
            lambda: (self._spotify_tab.loaded_tracks, self._spotify_tab.loaded_source_name)
        )
        self._benchmark_tab.state_changed.connect(self._sync_header_state)
        self._spotify_tab.state_changed.connect(self._sync_header_state)
        self._benchmark_tab.toast_requested.connect(self.show_toast)
        self._spotify_tab.toast_requested.connect(self.show_toast)
        self._spotify_tab.shutdown_ready.connect(self._finish_worker_shutdown)

        self._stack.addWidget(self._benchmark_tab)
        self._stack.addWidget(self._spotify_tab)
        body_row.addWidget(self._stack, 1)

        host_lay.addLayout(body_row, 1)
        shell_root.addWidget(self._chrome_host, 1)

        # Floating hover-expand command drawer + non-blocking toast pill
        self._nav_flyout = _NavPodFlyout(self._chrome_host)
        self._nav_rail.dwell_pod_triggered.connect(self._nav_flyout.open_for_pod)
        self._nav_rail.pod_pointer_left.connect(self._nav_flyout.schedule_close_check)
        self._toast = StudioToast(self._chrome_host)

        self._ink_overlay = InkBloomOverlay(self._shell)
        self._ink_overlay.setGeometry(self._shell.rect())

    def show_toast(self, message: str, tone: str = "accent") -> None:
        if hasattr(self, "_toast"):
            self._toast.show_message(message, tone=tone)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self).activated.connect(
            lambda: self.switch_tab(0, animate=True)
        )
        QShortcut(QKeySequence("Ctrl+2"), self).activated.connect(
            lambda: self.switch_tab(1, animate=True)
        )
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(
            self._trigger_active_run
        )
        QShortcut(QKeySequence("Ctrl+E"), self).activated.connect(
            self._trigger_active_export
        )
        QShortcut(QKeySequence("Ctrl+,"), self).activated.connect(
            self._trigger_active_params
        )
        QShortcut(QKeySequence("Ctrl+D"), self).activated.connect(
            self._trigger_active_data
        )
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(
            self._trigger_active_data
        )
        QShortcut(QKeySequence("Ctrl+F"), self).activated.connect(
            self._trigger_search_focus
        )
        QShortcut(QKeySequence("Ctrl+Q"), self).activated.connect(self.close)

    @Slot()
    def _trigger_search_focus(self) -> None:
        if self._current_tab_index == 1:
            self._spotify_tab.focus_search_box()

    @Slot(object, QPointF)
    def _on_switcher_clicked(self, idx: object, global_pos: QPointF) -> None:
        local_pt = QPointF(self._shell.mapFromGlobal(global_pos.toPoint()))
        self.switch_tab(int(idx), animate=True, origin=local_pt)

    @Slot(QPointF)
    def _request_close_from_global(self, global_pos: QPointF) -> None:
        self._close_origin_local = QPointF(
            self._shell.mapFromGlobal(global_pos.toPoint())
        )
        self.close()

    def close_immediately(self) -> None:
        """Bypass close liquid animation (used by automated verification scripts)."""
        self._close_portal_done = True
        self.close()

    @Slot()
    def _trigger_active_run(self) -> None:
        if self._current_tab_index == 0:
            self._benchmark_tab.trigger_run_or_cancel()
        elif self._spotify_tab.is_busy():
            self._spotify_tab.cancel_active_task()
        elif self._spotify_tab.can_optimize():
            self._spotify_tab.run_optimization()

    @Slot()
    def _trigger_active_params(self) -> None:
        self._nav_flyout.collapse_immediately()
        if self._current_tab_index == 0 and not self._benchmark_tab.is_running():
            self._benchmark_tab._open_hyperparams_dialog()
        elif self._current_tab_index == 1:
            self._spotify_tab._open_spotify_setup()

    @Slot()
    def _trigger_active_data(self) -> None:
        self._nav_flyout.collapse_immediately()
        if self._current_tab_index == 0 and not self._benchmark_tab.is_running():
            next_mode = (
                "sample_tracks"
                if self._benchmark_tab._dataset_kind == "synthetic"
                else "synthetic"
            )
            self._benchmark_tab._source_mode_chips.set_value(
                next_mode, emit=True, animate=True
            )
            msg = (
                "Đã chuyển sang nguồn dữ liệu kho nhạc"
                if next_mode == "sample_tracks"
                else "Đã chuyển sang dữ liệu sinh mô phỏng"
            )
            self.show_toast(msg, tone="info")
        elif self._current_tab_index == 1 and not self._spotify_tab.is_busy():
            self._spotify_tab._import_local_csv()

    @Slot()
    def _trigger_active_export(self) -> None:
        self._nav_flyout.collapse_immediately()
        if self._current_tab_index == 0:
            if self._benchmark_tab.can_export():
                self._benchmark_tab.export_results()
            else:
                self.show_toast("Hãy chạy thực nghiệm trước khi xuất CSV", tone="info")
        elif self._current_tab_index == 1:
            if self._spotify_tab.can_export():
                self._spotify_tab.export_tracklist()
            else:
                self.show_toast("Hãy xếp playlist trước khi xuất CSV", tone="info")

    def _make_hidpi_pixmap(self, logical_w: int, logical_h: int) -> QPixmap:
        dpr = max(1.0, self._shell.devicePixelRatioF())
        pix = QPixmap(
            max(1, int(round(logical_w * dpr))),
            max(1, int(round(logical_h * dpr))),
        )
        pix.setDevicePixelRatio(dpr)
        return pix

    def _grab_screen_hidpi(self, scr, rect: QRect) -> QPixmap:
        raw = scr.grabWindow(0, rect.x(), rect.y(), rect.width(), rect.height())
        out = self._make_hidpi_pixmap(rect.width(), rect.height())
        out.fill(QColor(T.BG_TOP))
        p = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(QRect(0, 0, rect.width(), rect.height()), raw)
        p.end()
        return out

    def _make_atmosphere_curtain(self, size: QSize) -> QPixmap:
        w = max(1, size.width())
        h = max(1, size.height())
        pix = self._make_hidpi_pixmap(w, h)
        p = QPainter(pix)
        pal = T.PALETTES[self._current_tab_index]
        grad = QLinearGradient(0.0, 0.0, 0.0, float(h))
        grad.setColorAt(0.0, QColor("#040806" if pal.is_dark else "#E6EFE8"))
        grad.setColorAt(1.0, QColor("#0B140E" if pal.is_dark else "#F4F9F5"))
        p.fillRect(0, 0, w, h, grad)
        p.end()
        return pix

    def _activate_live_layouts(self) -> None:
        if self._shell.layout() is not None:
            self._shell.layout().activate()
        self._top_bar.layout().activate()
        cur_page = self._stack.currentWidget()
        if cur_page is not None and cur_page.layout() is not None:
            cur_page.layout().activate()
        self._chrome_host.layout().activate()

    @Slot(QPointF)
    def _request_minimize_from_global(self, global_pos: QPointF | None = None) -> None:
        if self._shell.in_portal:
            return
        self._ink_overlay.finalize_immediately()
        if prefers_reduced_motion() or not self.isVisible():
            self.showMinimized()
            return

        if global_pos is None:
            global_pos = self._min_btn.center_global()
        origin = QPointF(self._shell.mapFromGlobal(global_pos.toPoint()))
        self._activate_live_layouts()
        curr_snap = self._shell.render_clean_snapshot()
        curtain = self._make_atmosphere_curtain(self._shell.size())

        self._window_morph_active = True

        def _finish_min() -> None:
            self._window_morph_active = False
            self.showMinimized()

        self._ink_overlay.bloom(
            old_pixmap=curr_snap,
            new_pixmap=curtain,
            origin=origin,
            to_dark=(self._current_tab_index == 0),
            duration_ms=520,
            accent_rim=True,
            fade_out_window=self,
            on_finished=_finish_min,
            kind="window",
        )

    @Slot()
    def _play_unminimize_bloom(self) -> None:
        if (
            prefers_reduced_motion()
            or not self.isVisible()
            or self.isMinimized()
            or self._shell.in_portal
        ):
            return
        self._ink_overlay.finalize_immediately()
        self._activate_live_layouts()
        live_snap = self._shell.render_clean_snapshot()
        curtain = self._make_atmosphere_curtain(self._shell.size())
        origin = QPointF(
            self._shell.width() * 0.5, max(10.0, float(self._shell.height()) - 12.0)
        )
        self._ink_overlay.bloom(
            old_pixmap=curtain,
            new_pixmap=live_snap,
            origin=origin,
            to_dark=(self._current_tab_index == 0),
            duration_ms=640,
            accent_rim=True,
            kind="window",
        )

    @Slot()
    def toggle_maximize_restore(self, global_pos: QPointF | None = None) -> None:
        if self._shell.in_portal:
            return

        # Atomically settle any active tab or window transition so rapid clicks never race
        self._ink_overlay.finalize_immediately()

        if prefers_reduced_motion() or not self.isVisible():
            if self.isMaximized():
                self.showNormal()
            else:
                self.showMaximized()
            self._refresh_window_icons()
            self._shell.update()
            return

        if not isinstance(global_pos, QPointF):
            global_pos = self._maximize_btn.center_global()

        scr = self.screen() or QGuiApplication.primaryScreen()
        if scr is None:
            if self.isMaximized():
                self.showNormal()
            else:
                self.showMaximized()
            self._refresh_window_icons()
            return

        if not self.isMaximized():
            # ── Liquid Maximize: Normal -> Maximized (165 FPS, clean HiDPI) ─
            old_geom = QRect(self.geometry())
            self._saved_normal_geom = old_geom
            avail = scr.availableGeometry()
            prev_avail = self._pre_max_avail
            self._pre_max_avail = QRect(avail)

            self._activate_live_layouts()
            clean_normal = self._shell.render_clean_snapshot()

            # Refresh desktop outside our window only when DWM isn't mid-restore
            if (
                self._desktop_backdrop_avail is None
                or prev_avail != avail
                or (time.perf_counter() - self._last_restore_finish_perf) > 0.09
            ):
                self._desktop_backdrop_avail = self._grab_screen_hidpi(scr, avail)

            pre_max_composite = QPixmap(self._desktop_backdrop_avail)
            pmp = QPainter(pre_max_composite)
            pmp.setRenderHint(QPainter.RenderHint.Antialiasing)
            pmp.drawPixmap(
                old_geom.x() - avail.x(),
                old_geom.y() - avail.y(),
                clean_normal,
            )
            pmp.end()

            self._window_morph_active = True
            self.showMaximized()
            self._shell.setGeometry(0, 0, avail.width(), avail.height())
            self._chrome_host.setGeometry(
                1, 1, max(10, avail.width() - 2), max(10, avail.height() - 2)
            )
            self._refresh_window_icons()
            self._activate_live_layouts()
            max_snap = self._shell.render_clean_snapshot()

            origin = QPointF(self._shell.mapFromGlobal(global_pos.toPoint()))

            def _done_max() -> None:
                self._window_morph_active = False
                self._shell.update()

            self._ink_overlay.bloom(
                old_pixmap=pre_max_composite,
                new_pixmap=max_snap,
                origin=origin,
                to_dark=(self._current_tab_index == 0),
                corner_radius=0.0,
                duration_ms=720,
                accent_rim=True,
                on_finished=_done_max,
                kind="window",
            )
        else:
            # ── Liquid Restore: Maximized -> Normal (165 FPS, clean HiDPI) ──
            avail = self._pre_max_avail or scr.availableGeometry()
            target_geom = self._saved_normal_geom
            if target_geom is None or target_geom.width() < 400:
                w = min(1380, avail.width() - 40)
                h = min(860, avail.height() - 40)
                target_geom = QRect(
                    avail.left() + (avail.width() - w) // 2,
                    avail.top() + (avail.height() - h) // 2,
                    w,
                    h,
                )

            self._activate_live_layouts()
            max_snap = self._shell.render_clean_snapshot()
            origin = QPointF(self._shell.mapFromGlobal(global_pos.toPoint()))
            self._window_morph_active = True

            # Build fresh HiDPI normal-sized snapshot offscreen
            tw = max(400, target_geom.width() - 2)
            th = max(300, target_geom.height() - 2)
            prev_host_geom = QRect(self._chrome_host.geometry())

            self._maximize_btn.set_maximized_state(False)
            self._chrome_host.setGeometry(1, 1, tw, th)
            self._top_bar.layout().activate()
            cur_page = self._stack.currentWidget()
            if cur_page is not None and cur_page.layout() is not None:
                cur_page.layout().activate()
            self._chrome_host.layout().activate()

            normal_pix = self._make_hidpi_pixmap(
                target_geom.width(), target_geom.height()
            )
            normal_pix.fill(Qt.GlobalColor.transparent)
            np_painter = QPainter(normal_pix)
            np_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            n_rect = QRectF(
                0.5,
                0.5,
                float(target_geom.width()) - 1.0,
                float(target_geom.height()) - 1.0,
            )
            n_path = QPainterPath()
            n_path.addRoundedRect(n_rect, 8.0, 8.0)
            np_painter.setClipPath(n_path)
            grad = QLinearGradient(n_rect.topLeft(), n_rect.bottomLeft())
            grad.setColorAt(0.0, QColor(T.BG_TOP))
            grad.setColorAt(1.0, QColor(T.BG_BOTTOM))
            np_painter.fillRect(
                QRectF(0.0, 0.0, float(target_geom.width()), float(target_geom.height())),
                grad,
            )
            self._chrome_host.render(
                np_painter,
                QPoint(1, 1),
                self._chrome_host.rect(),
                QWidget.RenderFlag.DrawChildren,
            )
            np_painter.setClipping(False)
            np_painter.setPen(QPen(QColor(T.LINE_STRONG), 1.0))
            np_painter.drawPath(n_path)
            np_painter.end()

            self._chrome_host.setGeometry(prev_host_geom)
            self._chrome_host.layout().activate()

            if (
                self._desktop_backdrop_avail is not None
                and abs(
                    self._desktop_backdrop_avail.width()
                    / max(1.0, self._desktop_backdrop_avail.devicePixelRatioF())
                    - avail.width()
                )
                < 2.0
            ):
                restore_canvas = QPixmap(self._desktop_backdrop_avail)
            else:
                restore_canvas = self._make_atmosphere_curtain(avail.size())

            cp = QPainter(restore_canvas)
            cp.setRenderHint(QPainter.RenderHint.Antialiasing)
            nx = target_geom.x() - avail.x()
            ny = target_geom.y() - avail.y()
            cp.drawPixmap(nx, ny, normal_pix)
            cp.end()

            def _done_restore() -> None:
                self.showNormal()
                self.setGeometry(target_geom)
                self._shell.setGeometry(0, 0, target_geom.width(), target_geom.height())
                self._activate_live_layouts()
                self._enable_dwm_rounded_corners()
                self._window_morph_active = False
                self._last_restore_finish_perf = time.perf_counter()
                self._refresh_window_icons()
                self._shell.update()

            self._ink_overlay.bloom(
                old_pixmap=max_snap,
                new_pixmap=restore_canvas,
                origin=origin,
                to_dark=(self._current_tab_index == 0),
                corner_radius=0.0,
                duration_ms=680,
                accent_rim=True,
                on_finished=_done_restore,
                kind="window",
            )

    def _refresh_window_icons(self) -> None:
        if hasattr(self, "_maximize_btn"):
            self._maximize_btn.set_maximized_state(self.isMaximized())
        for btn in self._win_buttons:
            btn.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast._reposition()
        if hasattr(self, "_nav_flyout") and self._nav_flyout.isVisible():
            self._nav_flyout.collapse_immediately()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == event.Type.WindowStateChange:
            self._refresh_window_icons()
            was_min = bool(event.oldState() & Qt.WindowState.WindowMinimized)
            if was_min and not self.isMinimized() and self._launch_played:
                QTimer.singleShot(14, self._play_unminimize_bloom)

    def _enable_dwm_rounded_corners(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            pref = ctypes.c_int(2)  # DWMWCP_ROUND (Windows 11 hardware rounded corners)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref)
            )
        except Exception:
            pass

    def showEvent(self, event: QShowEvent) -> None:
        if not self._launch_played and not prefers_reduced_motion():
            scr = self.screen() or QGuiApplication.primaryScreen()
            if scr is not None:
                self._shell._desktop_backdrop = scr.grabWindow(
                    0, self.x(), self.y(), self.width(), self.height()
                )
                avail = scr.availableGeometry()
                self._pre_max_avail = QRect(avail)
                self._desktop_backdrop_avail = self._grab_screen_hidpi(scr, avail)
            self._chrome_host.setVisible(False)
            self._shell.arm_launch_blank()
        super().showEvent(event)
        self._enable_dwm_rounded_corners()
        apply_win32_window_icon(int(self.winId()))
        if not self._launch_played:
            self._launch_played = True
            QTimer.singleShot(55, self._spotify_tab.ensure_initial_dataset)
            if prefers_reduced_motion():
                self._chrome_host.setVisible(True)
                self._brand.play_intro()
                self._benchmark_tab.play_intro()
            else:
                QTimer.singleShot(10, self._play_center_launch_portal)

    @Slot()
    def _play_center_launch_portal(self) -> None:
        self._chrome_host.setVisible(True)
        self._chrome_host.setGeometry(
            1, 1, max(10, self._shell.width() - 2), max(10, self._shell.height() - 2)
        )
        self._chrome_host.layout().activate()
        snap = self._shell.render_clean_snapshot()
        self._chrome_host.setVisible(False)
        center = QPointF(self._shell.width() / 2.0, self._shell.height() / 2.0)
        self._shell.start_portal(
            mode="launch",
            pixmap=snap,
            origin=center,
            duration_ms=T.MS_PORTAL_OPEN,
        )

    @Slot(str)
    def _on_portal_finished(self, mode: str) -> None:
        if mode == "launch":
            self._chrome_host.setVisible(True)
            self._shell.setFocus(Qt.FocusReason.OtherFocusReason)
            self._brand.play_intro()
            self._benchmark_tab.play_intro()
        elif mode == "close":
            self._close_portal_done = True
            self.close()

    def _apply_workspace_theme(self, index: int) -> None:
        T.set_workspace_palette(index)
        self._chrome_host.setStyleSheet(T.get_topbar_stylesheet(index))
        self._nav_rail.sync_active_workspace(index)
        self._brand.update()
        self._refresh_window_icons()
        self._shell.update()

    @Slot(int)
    def switch_tab(
        self,
        index: int,
        animate: bool = True,
        origin: QPointF | None = None,
    ) -> None:
        if (
            not 0 <= index < self._stack.count()
            or index == self._current_tab_index
            or self._shell.in_portal
        ):
            return

        if index == 1:
            self._spotify_tab.ensure_initial_dataset()

        if hasattr(self, "_nav_flyout"):
            self._nav_flyout.collapse_immediately()

        # If a Maximize/Restore/Minimize morph was in flight, finish it atomically first
        if self._window_morph_active:
            self._ink_overlay.finalize_immediately()

        should_anim = animate and self.isVisible() and self._chrome_host.isVisible()
        cascade_outward = should_anim and self._ink_overlay.is_tab_bloom_active

        old_snap: QPixmap | None = None
        if should_anim and not cascade_outward:
            self._ink_overlay.finalize_immediately()
            self._activate_live_layouts()
            old_snap = self._shell.render_clean_snapshot()

        if origin is None:
            g_pt = self._nav_rail.workspace_button_center_global(index)
            origin = QPointF(self._shell.mapFromGlobal(g_pt.toPoint()))

        self._current_tab_index = index
        self._apply_workspace_theme(index)
        self._stack.setCurrentIndex(index)
        self._sync_header_state()

        if should_anim:
            self._activate_live_layouts()
            new_snap = self._shell.render_clean_snapshot()
            radius = 0.0 if self.isMaximized() else T.RADIUS_WINDOW
            if cascade_outward and self._ink_overlay.push_tab_wave(
                new_pixmap=new_snap,
                origin=origin,
                to_dark=(index == 0),
                corner_radius=radius,
            ):
                return
            if old_snap is not None:
                self._ink_overlay.bloom(
                    old_pixmap=old_snap,
                    new_pixmap=new_snap,
                    origin=origin,
                    to_dark=(index == 0),
                    corner_radius=radius,
                    kind="tab",
                )

    @Slot()
    def _sync_header_state(self) -> None:
        if self._current_tab_index == 0:
            busy = self._benchmark_tab.is_running()
            text = "Đang chạy…" if busy else ""
            can_exp = self._benchmark_tab.can_export()
        else:
            busy = self._spotify_tab.is_busy()
            text = "Đang xếp…" if busy else ""
            can_exp = self._spotify_tab.can_export()
        if self._status_chip.text() != text:
            self._status_chip.setText(text)
        if self._last_busy_state != busy:
            self._last_busy_state = busy
            self._status_chip.set_busy_interactive(busy)
            self._status_chip.setProperty("busy", busy)
            self._status_chip.style().unpolish(self._status_chip)
            self._status_chip.style().polish(self._status_chip)
        self._nav_rail.sync_context_details(
            tab_index=self._current_tab_index,
            busy=busy,
            can_export=can_exp,
            dataset_kind=self._benchmark_tab._dataset_kind,
            spotify_connected=is_spotify_configured(),
        )
        if hasattr(self, "_nav_flyout") and self._nav_flyout.isVisible():
            self._nav_flyout.update()

    @Slot()
    def _finish_worker_shutdown(self) -> None:
        self._close_portal_done = False
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._spotify_tab.is_busy():
            event.ignore()
            self._shell.setEnabled(False)
            self._spotify_tab.shutdown_workers()
            return

        self._benchmark_tab.shutdown_workers()

        if (
            self._close_portal_done
            or prefers_reduced_motion()
            or not self.isVisible()
        ):
            super().closeEvent(event)
            return

        if self._shell.in_portal:
            event.ignore()
            return

        event.ignore()
        self._ink_overlay.finalize_immediately()
        self._chrome_host.setVisible(True)
        self._activate_live_layouts()
        snap = self._shell.render_clean_snapshot()
        self._chrome_host.setVisible(False)

        origin = self._close_origin_local
        if origin is None:
            g_pt = self._nav_rail.exit_button_center_global()
            origin = QPointF(self._shell.mapFromGlobal(g_pt.toPoint()))

        self._shell.start_portal(
            mode="close",
            pixmap=snap,
            origin=origin,
            duration_ms=T.MS_PORTAL_CLOSE,
        )

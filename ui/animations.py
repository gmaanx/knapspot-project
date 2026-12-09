from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any, Callable

from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QEasingCurve,
    QEvent,
    QIODevice,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSequentialAnimationGroup,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Property,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QEnterEvent,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QWidget,
)

from ui import theme as T

UI_FONT_FAMILY = "Segoe UI"
MONO_FONT_FAMILY = "Consolas"
_REDUCED_MOTION_OVERRIDE: bool | None = None

_MINIMAL_STROKE_SVGS: dict[str, str] = {
    "export": '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
    "play": '<path d="m8 5 11 7-11 7z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "playlist": '<path d="M3 6h14M3 11h11M3 16h7m7-3v8m-4-4h8"/>',
    "minimize": '<path d="M5 12h14"/>',
    "maximize": '<rect x="5" y="5" width="14" height="14" rx="2.5"/>',
    "restore": '<rect x="7" y="5" width="12" height="12" rx="2"/><path d="M5 9v8a2 2 0 0 0 2 2h8"/>',
    "search": '<circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.2" y2="16.2"/>',
    "close": '<line x1="17" y1="7" x2="7" y2="17"/><line x1="7" y1="7" x2="17" y2="17"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "folder": '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>',
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/>'
        '<line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/>'
        '<line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="2" y1="14" x2="6" y2="14"/>'
        '<line x1="10" y1="8" x2="14" y2="8"/>'
        '<line x1="18" y1="16" x2="22" y2="16"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41'
        'M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/>'
    ),
    "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "bench": (
        '<rect x="3" y="3" width="7" height="7" rx="1.8"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1.8"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1.8"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1.8"/>'
    ),
    "music": (
        '<path d="M9 18V5l12-2v13"/>'
        '<circle cx="6" cy="18" r="3"/>'
        '<circle cx="18" cy="16" r="3"/>'
    ),
    "power": '<path d="M18.36 6.64a9 9 0 1 1-12.73 0M12 2v10"/>',
}


def set_reduced_motion(enabled: bool | None) -> None:
    global _REDUCED_MOTION_OVERRIDE
    _REDUCED_MOTION_OVERRIDE = enabled


def prefers_reduced_motion() -> bool:
    if _REDUCED_MOTION_OVERRIDE is not None:
        return _REDUCED_MOTION_OVERRIDE

    env_flag = os.getenv("METAKNAPSACK_REDUCED_MOTION", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True

    if sys.platform == "win32":
        try:
            animations_enabled = ctypes.c_bool(True)
            ok = ctypes.windll.user32.SystemParametersInfoW(
                0x1042, 0, ctypes.byref(animations_enabled), 0
            )
            if ok and not animations_enabled.value:
                return True
        except Exception:
            pass

    return False


def lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    clamped = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(c1.red() + (c2.red() - c1.red()) * clamped)),
        int(round(c1.green() + (c2.green() - c1.green()) * clamped)),
        int(round(c1.blue() + (c2.blue() - c1.blue()) * clamped)),
        int(round(c1.alpha() + (c2.alpha() - c1.alpha()) * clamped)),
    )


def capture_frosted_backdrop(
    source_widget: QWidget,
    crop_rect: QRect,
    blur_passes: int = 2,
    downscale: int = 2,
    is_dark: bool | None = None,
    exclude_widget: QWidget | None = None,
    refract_radius: float = 20.0,
) -> QPixmap:
    """Capture `crop_rect` from `source_widget` with Liquid Glass rim refraction & frost."""
    pal = T.palette_for(source_widget)
    if is_dark is None:
        is_dark = pal.is_dark

    w = max(1, crop_rect.width())
    h = max(1, crop_rect.height())
    dpr = max(1.0, source_widget.devicePixelRatioF())
    px_w = max(1, int(round(w * dpr)))
    px_h = max(1, int(round(h * dpr)))
    raw = QPixmap(px_w, px_h)
    raw.setDevicePixelRatio(dpr)
    raw.fill(QColor(T.BG_TOP if is_dark else pal.bg_top))
    source_widget.render(
        raw,
        QPoint(0, 0),
        crop_rect,
        QWidget.RenderFlag.DrawWindowBackground | QWidget.RenderFlag.DrawChildren,
    )
    if not is_dark and exclude_widget is not None and exclude_widget.isVisible():
        ex_tl = exclude_widget.mapTo(source_widget, QPoint(0, 0)) - crop_rect.topLeft()
        p_ex = QPainter(raw)
        p_ex.fillRect(
            QRect(
                ex_tl.x() - 1,
                ex_tl.y() - 1,
                exclude_widget.width() + 2,
                exclude_widget.height() + 2,
            ),
            QColor(pal.bg_top),
        )
        p_ex.end()

    full_img = raw.toImage().convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    small_w = max(4, w // max(1, downscale))
    small_h = max(4, h // max(1, downscale))
    try:
        import numpy as np

        fbpl = full_img.bytesPerLine()
        fbuf = np.frombuffer(full_img.bits(), dtype=np.uint8)[: px_h * fbpl]
        full_arr = fbuf.reshape((px_h, fbpl // 4, 4))[:, :px_w, :].copy()

        # Convex Liquid Glass meniscus refraction along the rounded outer rim
        r_px = min(float(refract_radius) * dpr, px_w * 0.48, px_h * 0.48)
        band_px = min(15.0 * dpr, r_px)
        if band_px >= 2.0 and px_w >= 12 and px_h >= 12:
            yy, xx = np.meshgrid(
                np.arange(px_h, dtype=np.float32),
                np.arange(px_w, dtype=np.float32),
                indexing="ij",
            )
            sx = np.clip(xx, r_px, max(r_px, float(px_w - 1) - r_px))
            sy = np.clip(yy, r_px, max(r_px, float(px_h - 1) - r_px))
            vx = xx - sx
            vy = yy - sy
            vlen = np.hypot(vx, vy)
            dist_edge = r_px - vlen
            rim_t = np.clip(1.0 - np.maximum(dist_edge, 0.0) / band_px, 0.0, 1.0)
            inv_len = np.where(vlen > 1e-3, 1.0 / np.maximum(vlen, 1e-3), 0.0)
            pull = (rim_t ** 2.1) * (7.2 * dpr)
            src_x = np.clip(np.rint(xx - vx * inv_len * pull), 0, px_w - 1).astype(
                np.int32
            )
            src_y = np.clip(np.rint(yy - vy * inv_len * pull), 0, px_h - 1).astype(
                np.int32
            )
            full_arr = full_arr[src_y, src_x]

        refracted_bytes = full_arr.tobytes()
        refracted_qimg = QImage(
            refracted_bytes,
            px_w,
            px_h,
            px_w * 4,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        img = refracted_qimg.scaled(
            small_w,
            small_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        bpl = img.bytesPerLine()
        buf = np.frombuffer(img.bits(), dtype=np.uint8)[: small_h * bpl]
        arr = (
            buf.reshape((small_h, bpl // 4, 4))[:, :small_w, :]
            .copy()
            .astype(np.float32)
        )

        # Light-mode Liquid Glass: keep 100% of card borders, green accents & layout
        # contrast so the glass is genuinely see-through, while softly scattering local
        # surface light into deep black ink so thick text never forms muddy black stains.
        if not is_dark:
            b = arr[:, :, 0]
            g = arr[:, :, 1]
            r = arr[:, :, 2]
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            chroma = max_c - min_c
            # Only neutral dark text/icons (max_c < 216, low chroma) are ink;
            # card borders (#DCE4D9=228), sunken wells (#F2F6F0=246), alabaster (#ECEFEA=239),
            # green borders (#72C41B), and lime buttons (#90DE2F) have ink == 0.0!
            neutral_w = 1.0 - np.clip((chroma - 28.0) / 44.0, 0.0, 1.0)
            dark_w = np.clip((216.0 - max_c) / 30.0, 0.0, 1.0)
            ink = neutral_w * dark_w

            # Normalized convolution of non-ink neighbors fills ink footprints with the
            # exact local surface color (#E9F9D6 mint on Hero card, #FFFFFF on Bento cards),
            # falling back cleanly to warm alabaster inside thick display-font interiors.
            w_non_ink = (1.0 - ink)[:, :, None]
            num = arr[:, :, :3] * w_non_ink
            den = w_non_ink.copy()
            for _ in range(4):
                nh = np.pad(num, ((0, 0), (2, 2), (0, 0)), mode="edge")
                num = (
                    nh[:, 0:-4, :]
                    + 4.0 * nh[:, 1:-3, :]
                    + 6.0 * nh[:, 2:-2, :]
                    + 4.0 * nh[:, 3:-1, :]
                    + nh[:, 4:, :]
                ) * (1.0 / 16.0)
                nv = np.pad(num, ((2, 2), (0, 0), (0, 0)), mode="edge")
                num = (
                    nv[0:-4, :, :]
                    + 4.0 * nv[1:-3, :, :]
                    + 6.0 * nv[2:-2, :, :]
                    + 4.0 * nv[3:-1, :, :]
                    + nv[4:, :, :]
                ) * (1.0 / 16.0)

                dh = np.pad(den, ((0, 0), (2, 2), (0, 0)), mode="edge")
                den = (
                    dh[:, 0:-4, :]
                    + 4.0 * dh[:, 1:-3, :]
                    + 6.0 * dh[:, 2:-2, :]
                    + 4.0 * dh[:, 3:-1, :]
                    + dh[:, 4:, :]
                ) * (1.0 / 16.0)
                dv = np.pad(den, ((2, 2), (0, 0), (0, 0)), mode="edge")
                den = (
                    dv[0:-4, :, :]
                    + 4.0 * dv[1:-3, :, :]
                    + 6.0 * dv[2:-2, :, :]
                    + 4.0 * dv[3:-1, :, :]
                    + dv[4:, :, :]
                ) * (1.0 / 16.0)

            valid = np.clip(den / 0.22, 0.0, 1.0)
            fallback = np.array([239.0, 243.0, 238.0], dtype=np.float32)
            env_rgb = (num / np.maximum(den, 1e-3)) * valid + fallback * (1.0 - valid)
            lift = (ink * 0.95)[:, :, None]
            arr[:, :, :3] = arr[:, :, :3] * (1.0 - lift) + env_rgb * lift
            arr[:, :, 3] = 255.0

        # Separable [1, 4, 6, 4, 1]/16 binomial Gaussian frost kernel
        for _ in range(max(1, blur_passes)):
            p_h = np.pad(arr, ((0, 0), (2, 2), (0, 0)), mode="edge")
            arr = (
                p_h[:, 0:-4, :]
                + 4.0 * p_h[:, 1:-3, :]
                + 6.0 * p_h[:, 2:-2, :]
                + 4.0 * p_h[:, 3:-1, :]
                + p_h[:, 4:, :]
            ) * (1.0 / 16.0)
            p_v = np.pad(arr, ((2, 2), (0, 0), (0, 0)), mode="edge")
            arr = (
                p_v[0:-4, :, :]
                + 4.0 * p_v[1:-3, :, :]
                + 6.0 * p_v[2:-2, :, :]
                + 4.0 * p_v[3:-1, :, :]
                + p_v[4:, :, :]
            ) * (1.0 / 16.0)
        blurred_bytes = np.clip(arr, 0, 255).astype(np.uint8).tobytes()
        blurred_small = QImage(
            blurred_bytes,
            small_w,
            small_h,
            small_w * 4,
            QImage.Format.Format_ARGB32_Premultiplied,
        ).copy()
    except Exception:
        img = full_img.scaled(
            small_w,
            small_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        tiny = img.scaled(
            max(2, small_w // 2),
            max(2, small_h // 2),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        blurred_small = tiny.scaled(
            small_w,
            small_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    up = blurred_small.scaled(
        px_w,
        px_h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    out = QPixmap.fromImage(up)
    out.setDevicePixelRatio(dpr)
    return out


def paint_frosted_matte_shell(
    painter: QPainter,
    rect: QRectF,
    radius: float,
    pal: T.WorkspacePalette,
    backdrop: QPixmap | None = None,
    tint_alpha_dark: int = 168,
    tint_alpha_light: int = 72,
) -> QPainterPath:
    """Paint a crystal-translucent Liquid Glass container and return its clip path."""
    shell = QPainterPath()
    shell.addRoundedRect(rect, radius, radius)

    if pal.is_dark:
        sh_rect = rect.adjusted(1.0, 2.5, 1.0, 2.5)
        sh_path = QPainterPath()
        sh_path.addRoundedRect(sh_rect, radius, radius)
        painter.fillPath(sh_path, QColor(0, 0, 0, 72))
    else:
        # Clipped outer ambient elevation so zero shadow tint enters the clear glass
        outer_bounds = QPainterPath()
        outer_bounds.addRect(rect.adjusted(-8.0, -8.0, 8.0, 8.0))
        outside_shell = outer_bounds.subtracted(shell)
        painter.save()
        painter.setClipPath(outside_shell)
        for dx, dy, alpha in ((0.5, 1.5, 16), (1.0, 2.8, 10)):
            sh_p = QPainterPath()
            sh_p.addRoundedRect(rect.adjusted(dx, dy, dx, dy), radius, radius)
            painter.fillPath(sh_p, QColor(24, 44, 30, alpha))
        painter.restore()

    painter.save()
    painter.setClipPath(shell)

    if backdrop is not None and not backdrop.isNull():
        painter.drawPixmap(int(rect.left()), int(rect.top()), backdrop)
    elif not pal.is_dark:
        painter.fillPath(shell, QColor(248, 251, 248, 210))

    if pal.is_dark:
        matte_tint = QColor(15, 24, 18, tint_alpha_dark)
        painter.fillPath(shell, matte_tint)

        sheen = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        sheen.setColorAt(0.0, QColor(255, 255, 255, 24))
        sheen.setColorAt(0.45, QColor(255, 255, 255, 4))
        sheen.setColorAt(1.0, QColor(0, 0, 0, 8))
        painter.fillPath(shell, sheen)

        inner_rim_pen = QPen(QColor(255, 255, 255, 36), 1.0)
        outer_rim_pen = QPen(QColor(255, 255, 255, 40), 1.0)
    else:
        # True see-through Liquid Glass glaze: light translucent veil + crystal-clear center
        # + diagonal specular catchlights at top-left & bottom-right corners.
        glass_glaze = QColor(255, 255, 255, tint_alpha_light)
        painter.fillPath(shell, glass_glaze)

        spec = QLinearGradient(rect.topLeft(), rect.bottomRight())
        spec.setColorAt(0.00, QColor(255, 255, 255, 118))
        spec.setColorAt(0.20, QColor(255, 255, 255, 12))
        spec.setColorAt(0.52, QColor(255, 255, 255, 0))
        spec.setColorAt(0.80, QColor(255, 255, 255, 10))
        spec.setColorAt(1.00, QColor(255, 255, 255, 68))
        painter.fillPath(shell, spec)

        rim_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        rim_grad.setColorAt(0.00, QColor(255, 255, 255, 245))
        rim_grad.setColorAt(0.45, QColor(255, 255, 255, 110))
        rim_grad.setColorAt(1.00, QColor(255, 255, 255, 215))
        inner_rim_pen = QPen(rim_grad, 1.35)
        outer_rim_pen = QPen(QColor(30, 56, 36, 44), 1.0)

    inner_p = QPainterPath()
    inner_p.addRoundedRect(
        rect.adjusted(1.0, 1.0, -1.0, -1.0),
        max(1.0, radius - 1.0),
        max(1.0, radius - 1.0),
    )
    painter.setPen(inner_rim_pen)
    painter.drawPath(inner_p)
    painter.restore()

    painter.setPen(outer_rim_pen)
    painter.drawPath(shell)
    return shell


def make_water_rise_curve() -> QEasingCurve:
    return T.ease_water_rise()


def make_water_drain_curve() -> QEasingCurve:
    return T.ease_flow()


def make_snappy_curve() -> QEasingCurve:
    curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
    curve.addCubicBezierSegment(
        QPointF(0.2, 0.0), QPointF(0.0, 1.0), QPointF(1.0, 1.0)
    )
    return curve


# ── Unified 120–165+ FPS High-Refresh Frame Engine ───────────────────────
class _HighRefreshClock:
    """Persistent TIME_PERIODIC PreciseTimer driving all motion at 144–175+ FPS."""

    def __init__(self) -> None:
        self._subscribers: set[Any] = set()
        self._timer: QTimer | None = None
        self._last_perf: float = 0.0
        self._min_dt_s: float = 0.0048
        self._win_period_active = False

    def _sync_rate(self) -> None:
        scr = QGuiApplication.primaryScreen()
        hz = float(scr.refreshRate()) if scr is not None else 165.0
        target_hz = max(144.0, min(240.0, hz))
        self._min_dt_s = 0.84 / target_hz

    def _set_os_high_precision(self, active: bool) -> None:
        if sys.platform != "win32" or active == self._win_period_active:
            return
        try:
            if active:
                ctypes.windll.winmm.timeBeginPeriod(1)
            else:
                ctypes.windll.winmm.timeEndPeriod(1)
            self._win_period_active = active
        except Exception:
            pass

    def register(self, item: Any) -> None:
        was_empty = not self._subscribers
        self._subscribers.add(item)
        if self._timer is None:
            self._timer = QTimer()
            self._timer.setTimerType(Qt.TimerType.PreciseTimer)
            self._timer.setInterval(4)
            self._timer.timeout.connect(self._tick_all)
        if was_empty or not self._timer.isActive():
            self._set_os_high_precision(True)
            self._sync_rate()
            self._last_perf = time.perf_counter()
            self._timer.start()

    def unregister(self, item: Any) -> None:
        self._subscribers.discard(item)
        if not self._subscribers and self._timer is not None:
            try:
                self._timer.stop()
            except RuntimeError:
                self._timer = None
            self._set_os_high_precision(False)

    def _tick_all(self) -> None:
        if not self._subscribers:
            if self._timer is not None:
                try:
                    self._timer.stop()
                except RuntimeError:
                    self._timer = None
            self._set_os_high_precision(False)
            return

        now = time.perf_counter()
        raw_dt = now - self._last_perf
        if raw_dt < self._min_dt_s:
            return
        dt = min(0.05, max(0.0005, raw_dt))
        self._last_perf = now

        dead: list[Any] = []
        for item in list(self._subscribers):
            try:
                if not item._tick_high_fps(now, dt) and not getattr(
                    item, "_running", False
                ):
                    dead.append(item)
            except RuntimeError:
                dead.append(item)
        for item in dead:
            self._subscribers.discard(item)

        if not self._subscribers and self._timer is not None:
            try:
                self._timer.stop()
            except RuntimeError:
                self._timer = None
            self._set_os_high_precision(False)


HIGH_FPS_CLOCK = _HighRefreshClock()


class SmoothTween(QObject):
    """Sub-millisecond 144–165+ FPS replacement for 60Hz-locked QVariantAnimation."""

    valueChanged = Signal(object)
    finished = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._duration_ms = 240
        self._start_val = 0.0
        self._end_val = 1.0
        self._curve = QEasingCurve(QEasingCurve.Type.OutCubic)
        self._start_perf = 0.0
        self._running = False

    def setDuration(self, ms: int) -> None:
        self._duration_ms = max(1, int(ms))

    def duration(self) -> int:
        return self._duration_ms

    def setStartValue(self, val: float) -> None:
        self._start_val = float(val)

    def setEndValue(self, val: float) -> None:
        self._end_val = float(val)

    def setEasingCurve(self, curve: QEasingCurve | QEasingCurve.Type) -> None:
        self._curve = (
            curve if isinstance(curve, QEasingCurve) else QEasingCurve(curve)
        )

    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        self._start_perf = time.perf_counter()
        self._running = True
        HIGH_FPS_CLOCK.register(self)

    def stop(self) -> None:
        if self._running:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if not self._running:
            return False
        dur_s = max(0.001, self._duration_ms / 1000.0)
        raw = (now - self._start_perf) / dur_s
        if raw >= 1.0:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
            self.valueChanged.emit(self._end_val)
            self.finished.emit()
            return True
        eased = self._curve.valueForProgress(max(0.0, raw))
        val = self._start_val + (self._end_val - self._start_val) * eased
        self.valueChanged.emit(val)
        return True


def configure_application_fonts(app: QApplication) -> tuple[str, str]:
    global UI_FONT_FAMILY, MONO_FONT_FAMILY
    families = set(QFontDatabase.families())

    for candidate in (
        "Inter",
        "Segoe UI Variable Text",
        "Segoe UI Variable",
        "Segoe UI",
        "SF Pro Text",
    ):
        if candidate in families:
            UI_FONT_FAMILY = candidate
            break

    for candidate in (
        "JetBrains Mono",
        "Cascadia Mono",
        "Consolas",
        "Courier New",
    ):
        if candidate in families:
            MONO_FONT_FAMILY = candidate
            break

    base_font = QFont(UI_FONT_FAMILY, 10)
    base_font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(base_font)
    return UI_FONT_FAMILY, MONO_FONT_FAMILY


def make_ui_font(
    pixel_size: int = 13, weight: QFont.Weight = QFont.Weight.Normal
) -> QFont:
    font = QFont(UI_FONT_FAMILY)
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    return font


def make_table_mono_font(pixel_size: int = 12, bold: bool = False) -> QFont:
    font = QFont(MONO_FONT_FAMILY)
    font.setPixelSize(pixel_size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    font.setStyleHint(QFont.StyleHint.Monospace)
    return font


_ICON_CACHE: dict[tuple[str, str, int, float], QIcon] = {}


def create_minimal_icon(
    name: str,
    color: str = "#FFFFFF",
    size: int = 15,
    stroke_width: float = 2.0,
) -> QIcon:
    key = (name, color, size, stroke_width)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    body = _MINIMAL_STROKE_SVGS.get(name, _MINIMAL_STROKE_SVGS["sliders"])
    svg_markup = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg_markup.encode("utf-8")))
    dpr = 2
    pixmap = QPixmap(size * dpr, size * dpr)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()
    icon = QIcon(pixmap)
    _ICON_CACHE[key] = icon
    return icon


# ── Organic rising water (for action buttons) ────────────────────────────
def build_organic_water_paths(
    rect: QRectF,
    progress: float,
    elapsed: float,
    phases: tuple[float, float, float, float],
    slosh_tilt: float = 0.0,
    turbulence_boost: float = 1.0,
    clamp_top: bool = False,
) -> tuple[QPainterPath, QPainterPath]:
    w = rect.width()
    h = rect.height()
    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.001 or w <= 2.0 or h <= 2.0:
        return QPainterPath(), QPainterPath()

    if p >= 0.997 and abs(slosh_tilt) < 0.25:
        full = QPainterPath()
        full.addRect(rect.adjusted(-2.0, -2.0, 2.0, 2.0))
        return full, QPainterPath()

    y_base = rect.bottom() + 2.5 - p * (h + 5.0)
    rim_calm = 1.0 - (p ** 4.5)
    rise_bell = max(0.28, math.sin(math.pi * (p ** 0.72)))
    chop_amp = min(h * 0.22, 6.4) * rise_bell * rim_calm * turbulence_boost

    # Calm, gentle, soothing water harmonics (~60% slower angular velocities)
    harmonics = (
        (165.0, 1.45, 0.45, 0.8),
        (104.0, -2.15, 0.32, 1.3),
        (68.0, 3.05, 0.16, 1.9),
        (44.0, -4.10, 0.08, 2.6),
    )

    step = 5.0
    n_steps = max(8, int(math.ceil((w + 8.0) / step)))
    x0 = rect.left() - 4.0
    dx = (w + 8.0) / n_steps
    min_y = rect.top() + 1.5 if clamp_top else -1e6
    max_y = rect.bottom() + 4.0

    pts: list[QPointF] = []
    two_pi = 2.0 * math.pi
    for i in range(n_steps + 1):
        x = x0 + i * dx
        u = (x - rect.center().x()) / max(1.0, w)
        eta = 0.0
        for idx, (wl, omega, weight, mod_w) in enumerate(harmonics):
            ph = phases[idx]
            breath = 0.72 + 0.28 * math.sin(mod_w * elapsed + ph * 1.7)
            eta += weight * breath * math.sin(two_pi * x / wl + omega * elapsed + ph)
        # Parabolic wall run-up + linear shallow-water slosh tilt
        wall_curl = -0.22 * abs(slosh_tilt) * (4.0 * u * u - 0.33)
        y = y_base + chop_amp * eta + (slosh_tilt * u + wall_curl) * max(0.32, rim_calm)
        y = max(min_y, min(max_y, y))
        pts.append(QPointF(x, y))

    surface = QPainterPath()
    surface.moveTo(pts[0])
    for i in range(len(pts) - 1):
        mid = QPointF(
            0.5 * (pts[i].x() + pts[i + 1].x()),
            0.5 * (pts[i].y() + pts[i + 1].y()),
        )
        surface.quadTo(pts[i], mid)
    surface.lineTo(pts[-1])

    body = QPainterPath(surface)
    bottom_y = rect.bottom() + 6.0
    body.lineTo(pts[-1].x(), bottom_y)
    body.lineTo(pts[0].x(), bottom_y)
    body.closeSubpath()
    return body, surface


def _smooth_closed_curve(pts: list[QPointF]) -> QPainterPath:
    n = len(pts)
    if n < 3:
        return QPainterPath()
    path = QPainterPath()
    path.moveTo(
        0.5 * (pts[-1].x() + pts[0].x()),
        0.5 * (pts[-1].y() + pts[0].y()),
    )
    for i in range(n):
        nxt = pts[(i + 1) % n]
        path.quadTo(
            pts[i],
            QPointF(0.5 * (pts[i].x() + nxt.x()), 0.5 * (pts[i].y() + nxt.y())),
        )
    path.closeSubpath()
    return path


# ── Zero-Clipper 60fps Liquid Workspace Spread (White ↔ Black) ──────────
def build_ink_bloom_paths(
    bounds: QRectF,
    origin: QPointF,
    progress: float,
    seeds: tuple[float, ...],
) -> tuple[QPainterPath, QPainterPath]:
    """Return (leading_halo_path, inner_liquid_path) with calm, unhurried swells."""
    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.001:
        empty = QPainterPath()
        return empty, empty

    if p >= 0.999:
        full = QPainterPath()
        full.addRect(bounds.adjusted(-4.0, -4.0, 4.0, 4.0))
        return full, full

    ox, oy = origin.x(), origin.y()
    max_dist = max(
        math.hypot(ox - bounds.left(), oy - bounds.top()),
        math.hypot(bounds.right() - ox, oy - bounds.top()),
        math.hypot(ox - bounds.left(), bounds.bottom() - oy),
        math.hypot(bounds.right() - ox, bounds.bottom() - oy),
    )

    # Pure linear distance over ease_ink() so initial expansion is soft and unhurried
    target_reach = max_dist + 190.0
    base_r = 10.0 * p + p * target_reach

    sweep_bell = math.sin(math.pi * min(1.0, p * 0.98)) ** 0.72
    end_taper = max(0.0, 1.0 - (p ** 4.2))
    plume_amp = min(base_r * 0.25, (12.0 + 96.0 * sweep_bell) * end_taper)
    halo_vis = (0.35 + 0.65 * sweep_bell) * end_taper

    w_a, w_b = seeds[0], seeds[1]
    p1, p2, p3, p4 = seeds[2:6]

    n_samples = 96
    step_ang = math.tau / n_samples
    inner_pts: list[QPointF] = []
    halo_pts: list[QPointF] = []

    for i in range(n_samples):
        theta = i * step_ang
        # Slow, gentle angular drift matching Dashboard V14's organic liquid edge
        warped = (
            theta
            + 0.18 * math.sin(2.0 * theta + w_a + 0.38 * p)
            + 0.11 * math.sin(4.0 * theta + w_b - 0.52 * p)
        )
        lobe_broad = math.sin(4.0 * warped + p1 + 0.55 * p)
        lobe_main = math.sin(7.0 * warped + p2 - 0.85 * p)
        lobe_soft = math.sin(11.0 * warped + p3 + 1.15 * p)

        delta = 0.44 * lobe_broad + 0.38 * lobe_main + 0.18 * lobe_soft
        r_in = max(4.0, base_r + plume_amp * delta)
        halo_w = (
            4.5 + 6.5 * (0.5 + 0.5 * math.sin(5.0 * warped + p4 + 0.9 * p))
        ) * halo_vis
        r_halo = r_in + halo_w

        ct = math.cos(theta)
        st = math.sin(theta)
        inner_pts.append(QPointF(ox + r_in * ct, oy + r_in * st))
        halo_pts.append(QPointF(ox + r_halo * ct, oy + r_halo * st))

    return _smooth_closed_curve(halo_pts), _smooth_closed_curve(inner_pts)


class _BloomWave:
    """Single outward-expanding liquid wave layer."""

    _NEXT_SEQ = 1
    __slots__ = (
        "seq_id",
        "pixmap",
        "origin",
        "to_dark",
        "accent_rim",
        "seeds",
        "start_perf",
        "duration_s",
        "progress",
    )

    def __init__(
        self,
        pixmap: QPixmap,
        origin: QPointF,
        to_dark: bool,
        accent_rim: bool,
        seeds: tuple[float, ...],
        start_perf: float,
        duration_ms: int,
        progress: float = 0.0,
    ) -> None:
        self.seq_id = _BloomWave._NEXT_SEQ
        _BloomWave._NEXT_SEQ += 1
        self.pixmap = pixmap
        self.origin = origin
        self.to_dark = to_dark
        self.accent_rim = accent_rim
        self.seeds = seeds
        self.start_perf = start_perf
        self.duration_s = max(0.05, duration_ms / 1000.0)
        self.progress = progress


class InkBloomOverlay(QWidget):
    """High-refresh 165fps outward-cascading liquid spread for workspace & window transitions."""

    finished = Signal()
    _MAX_CONCURRENT_WAVES = 4

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._base_pixmap: QPixmap | None = None
        self._waves: list[_BloomWave] = []
        self._kind = "generic"
        self._corner_radius = T.RADIUS_WINDOW
        self._fade_window: QWidget | None = None
        self._done_callback: Callable[[], None] | None = None
        self._curve = T.ease_ink()
        self._running = False
        self.hide()

    @property
    def is_active(self) -> bool:
        return self._running and bool(self._waves) and self.isVisible()

    @property
    def is_tab_bloom_active(self) -> bool:
        return self.is_active and self._kind == "tab"

    def cancel_active(self) -> None:
        if self._running:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
        if self._fade_window is not None:
            self._fade_window.setWindowOpacity(1.0)
            self._fade_window = None
        self._done_callback = None
        self._base_pixmap = None
        self._waves.clear()
        self._kind = "generic"
        self.hide()

    def finalize_immediately(self) -> None:
        """Atomically complete any in-flight transition so rapid clicks never strand state."""
        if self._running:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
        cb = self._done_callback
        self._done_callback = None
        fade_win = self._fade_window
        self._fade_window = None
        self._base_pixmap = None
        self._waves.clear()
        self._kind = "generic"
        self.hide()
        if cb is not None:
            cb()
        if fade_win is not None:
            fade_win.setWindowOpacity(1.0)

    def render_current_frame(self, size: QSize) -> QPixmap:
        """Render exact current composite frame into an offscreen HiDPI QPixmap."""
        dpr = max(1.0, self.devicePixelRatioF())
        pix = QPixmap(
            max(1, int(round(size.width() * dpr))),
            max(1, int(round(size.height() * dpr))),
        )
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor(T.BG_TOP))
        p = QPainter(pix)
        self._paint_into(p, QRectF(0.0, 0.0, float(size.width()), float(size.height())))
        p.end()
        return pix

    def push_tab_wave(
        self,
        new_pixmap: QPixmap,
        origin: QPointF,
        to_dark: bool,
        corner_radius: float = T.RADIUS_WINDOW,
    ) -> bool:
        """Spawn a new outward-expanding wave on top of existing moving waves (never retracts)."""
        if not self.is_tab_bloom_active:
            return False

        now = time.perf_counter()
        # Gently accelerate older waves outward (C0-continuous, zero jump!) so rapid spam stays 165fps
        if len(self._waves) >= 2:
            for w in self._waves:
                raw = max(0.0, min(1.0, (now - w.start_perf) / w.duration_s))
                new_dur = max(0.24, w.duration_s * 0.84)
                w.start_perf = now - raw * new_dur
                w.duration_s = new_dur

        rng = random.Random(time.perf_counter_ns() & 0xFFFFFFFF)
        seeds = tuple(rng.uniform(0.0, math.tau) for _ in range(8))
        self._corner_radius = corner_radius
        self._waves.append(
            _BloomWave(
                pixmap=new_pixmap,
                origin=origin,
                to_dark=to_dark,
                accent_rim=False,
                seeds=seeds,
                start_perf=now,
                duration_ms=int(round(T.MS_INK_WIPE * 0.85)),
            )
        )
        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        self._running = True
        HIGH_FPS_CLOCK.register(self)
        self.show()
        self.raise_()
        self.update()
        return True

    def bloom(
        self,
        old_pixmap: QPixmap,
        new_pixmap: QPixmap,
        origin: QPointF,
        to_dark: bool = False,
        corner_radius: float = T.RADIUS_WINDOW,
        duration_ms: int | None = None,
        accent_rim: bool = False,
        fade_out_window: QWidget | None = None,
        on_finished: Callable[[], None] | None = None,
        kind: str = "generic",
    ) -> None:
        if self._running:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
        if self._fade_window is not None:
            self._fade_window.setWindowOpacity(1.0)
            self._fade_window = None

        if prefers_reduced_motion():
            self._base_pixmap = None
            self._waves.clear()
            self._kind = "generic"
            self.hide()
            if on_finished is not None:
                on_finished()
            self.finished.emit()
            return

        rng = random.Random(time.perf_counter_ns() & 0xFFFFFFFF)
        seeds = tuple(rng.uniform(0.0, math.tau) for _ in range(8))
        dur = int(duration_ms) if duration_ms is not None else T.MS_INK_WIPE

        self._base_pixmap = old_pixmap
        self._waves = [
            _BloomWave(
                pixmap=new_pixmap,
                origin=origin,
                to_dark=to_dark,
                accent_rim=accent_rim,
                seeds=seeds,
                start_perf=time.perf_counter(),
                duration_ms=dur,
            )
        ]
        self._corner_radius = corner_radius
        self._fade_window = fade_out_window
        self._done_callback = on_finished
        self._kind = kind

        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        self._running = True
        HIGH_FPS_CLOCK.register(self)
        self.show()
        self.raise_()
        self.update()

    def set_virtual_bloom(
        self,
        old_pixmap: QPixmap,
        new_pixmap: QPixmap,
        origin: QPointF,
        progress: float,
        to_dark: bool = False,
        seeds: tuple[float, ...] | None = None,
        corner_radius: float = T.RADIUS_WINDOW,
        accent_rim: bool = False,
    ) -> None:
        if self._running:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
        self._done_callback = None
        self._fade_window = None
        self._kind = "generic"
        p = max(0.0, min(1.0, float(progress)))
        use_seeds = seeds or (0.4, 1.3, 0.2, 1.9, 3.1, 4.4, 2.2, 5.1)
        self._base_pixmap = old_pixmap
        self._corner_radius = corner_radius
        self._waves = [
            _BloomWave(
                pixmap=new_pixmap,
                origin=origin,
                to_dark=to_dark,
                accent_rim=accent_rim,
                seeds=use_seeds,
                start_perf=time.perf_counter(),
                duration_ms=T.MS_INK_WIPE,
                progress=p,
            )
        ]
        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        if 0.0 < p < 1.0:
            self.show()
            self.raise_()
        else:
            self.hide()
        self.update()

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if not self._running or not self._waves:
            self._running = False
            return False

        completed_idx = -1
        for i, w in enumerate(self._waves):
            raw = (now - w.start_perf) / w.duration_s
            if raw >= 1.0:
                w.progress = 1.0
                completed_idx = i
            else:
                w.progress = self._curve.valueForProgress(max(0.0, raw))

        if completed_idx >= 0:
            self._base_pixmap = self._waves[completed_idx].pixmap
            del self._waves[: completed_idx + 1]

        if self._fade_window is not None and self._waves:
            p = self._waves[-1].progress
            fade_p = max(0.0, (p - 0.30) / 0.70)
            self._fade_window.setWindowOpacity(max(0.04, 1.0 - 0.96 * fade_p))

        if not self._waves:
            self._running = False
            HIGH_FPS_CLOCK.unregister(self)
            self._on_done()
            return True

        self.update()
        return True

    def _on_done(self) -> None:
        cb = self._done_callback
        self._done_callback = None
        fade_win = self._fade_window
        self._fade_window = None
        self._base_pixmap = None
        self._waves.clear()
        self._kind = "generic"
        if cb is not None:
            cb()
        if fade_win is not None:
            fade_win.setWindowOpacity(1.0)
        self.hide()
        self.finished.emit()

    @staticmethod
    def _blit_fitted(painter: QPainter, bounds: QRectF, pix: QPixmap) -> None:
        dpr = max(1.0, pix.devicePixelRatioF())
        pw = pix.width() / dpr
        ph = pix.height() / dpr
        if abs(pw - bounds.width()) < 1.5 and abs(ph - bounds.height()) < 1.5:
            painter.drawPixmap(0, 0, pix)
        else:
            painter.drawPixmap(bounds.toRect(), pix)

    def _paint_into(self, painter: QPainter, bounds: QRectF) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._base_pixmap is not None:
            self._blit_fitted(painter, bounds, self._base_pixmap)
        elif self._waves:
            self._blit_fitted(painter, bounds, self._waves[-1].pixmap)
            return
        else:
            painter.fillRect(bounds, QColor(T.BG_TOP))
            return

        for w in self._waves:
            if w.progress <= 0.001:
                continue
            if w.progress >= 0.999:
                self._blit_fitted(painter, bounds, w.pixmap)
                continue

            halo_p, inner_p = build_ink_bloom_paths(
                bounds=bounds,
                origin=w.origin,
                progress=w.progress,
                seeds=w.seeds,
            )
            if inner_p.isEmpty():
                continue

            fade_tail = max(0.0, min(1.0, (1.0 - w.progress) * 3.5))

            if fade_tail > 0.01 and not halo_p.isEmpty():
                halo_c = (
                    QColor(8, 12, 9, int(round(36 * fade_tail)))
                    if w.to_dark
                    else QColor(240, 245, 238, int(round(42 * fade_tail)))
                )
                painter.fillPath(halo_p, halo_c)

            painter.save()
            painter.setClipPath(inner_p, Qt.ClipOperation.IntersectClip)
            self._blit_fitted(painter, bounds, w.pixmap)
            painter.restore()

            if w.accent_rim and fade_tail > 0.01:
                r, g, b = T.LIME_RGB
                painter.setPen(QPen(QColor(r, g, b, int(round(155 * fade_tail))), 1.5))
                painter.drawPath(inner_p)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        bounds = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        self._paint_into(painter, bounds)
        painter.end()


# ── Brand mark & Native Multi-Resolution Windows Icon ────────────────────
def _draw_brand_mark(
    painter: QPainter,
    rect: QRectF,
    opening: float = 1.0,
    pal: T.WorkspacePalette | None = None,
    slosh_px: float = 0.0,
    for_app_icon: bool = False,
) -> None:
    p = pal or T.PALETTES[T.ACTIVE_WORKSPACE]
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    inset = max(0.8, rect.width() * 0.04)
    box = rect.adjusted(inset, inset, -inset, -inset)
    radius = box.width() * 0.28
    shell = QPainterPath()
    shell.addRoundedRect(box, radius, radius)

    if for_app_icon:
        bg_grad = QLinearGradient(box.topLeft(), box.bottomRight())
        bg_grad.setColorAt(0.0, QColor("#142219"))
        bg_grad.setColorAt(1.0, QColor("#09110C"))
        painter.fillPath(shell, bg_grad)
    else:
        badge_bg = p.surface if p.is_dark else "#131B15"
        painter.fillPath(shell, QColor(badge_bg))

    painter.save()
    painter.setClipPath(shell)

    # Subtle S-curve liquid wave across bottom of the emblem
    pool_h = box.height() * (0.36 if for_app_icon else 0.26)
    pool_y = box.bottom() - pool_h
    eff_slosh = -11.0 if (for_app_icon and abs(slosh_px) < 0.01) else slosh_px
    tilt = max(-box.height() * 0.20, min(box.height() * 0.20, eff_slosh * (box.width() / 95.0)))
    wave = QPainterPath()
    wave.moveTo(box.left() - 2.0, pool_y - tilt * 0.55)
    wave.cubicTo(
        box.left() + box.width() * 0.35,
        pool_y - tilt * 0.35 - box.height() * 0.04,
        box.left() + box.width() * 0.68,
        pool_y + tilt * 0.35 + box.height() * 0.04,
        box.right() + 2.0,
        pool_y + tilt * 0.55,
    )
    wave.lineTo(box.right() + 2.0, box.bottom() + 2.0)
    wave.lineTo(box.left() - 2.0, box.bottom() + 2.0)
    wave.closeSubpath()
    painter.fillPath(wave, QColor(166, 238, 70, 38 if for_app_icon else 28))
    if for_app_icon:
        painter.setPen(QPen(QColor(166, 238, 70, 145), max(1.0, box.width() * 0.016)))
        crest = QPainterPath()
        crest.moveTo(box.left() - 2.0, pool_y - tilt * 0.55)
        crest.cubicTo(
            box.left() + box.width() * 0.35,
            pool_y - tilt * 0.35 - box.height() * 0.04,
            box.left() + box.width() * 0.68,
            pool_y + tilt * 0.35 + box.height() * 0.04,
            box.right() + 2.0,
            pool_y + tilt * 0.55,
        )
        painter.drawPath(crest)

    pad = box.width() * 0.21
    gap = max(1.8, box.width() * 0.075)
    bar_w = (box.width() - pad * 2.0 - gap * 2.0) / 3.0
    bar_r = max(1.5, bar_w * 0.42)
    base_heights = (0.44, 0.76, 0.58)
    slosh_norm = max(-0.22, min(0.22, slosh_px / 65.0))
    side_bar_c = QColor("#7FA387") if for_app_icon else (
        QColor("#8CA090") if not p.is_dark else QColor(p.muted)
    )
    mid_bar_c = QColor("#A6EE46")
    inner_h = box.height() - pad * 2.0
    for idx, h_frac in enumerate(base_heights):
        bar_slosh = (idx - 1) * slosh_norm
        eff_frac = max(0.18, min(0.92, h_frac + bar_slosh))
        bh = inner_h * eff_frac * max(0.25, opening)
        bx = box.left() + pad + idx * (bar_w + gap)
        by = box.bottom() - pad - bh
        b_path = QPainterPath()
        b_path.addRoundedRect(QRectF(bx, by, bar_w, bh), bar_r, bar_r)
        painter.fillPath(b_path, mid_bar_c if idx == 1 else side_bar_c)
    painter.restore()

    rim_c = QColor(166, 238, 70, 92) if for_app_icon else QColor(p.line_strong)
    painter.setPen(QPen(rim_c, max(1.0, box.width() * 0.022)))
    painter.drawPath(shell)
    painter.restore()


class BrandMarkWidget(QWidget):
    def __init__(self, size: int = 26, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._opening = 1.0
        self._intro = SmoothTween(self)
        self._intro.setDuration(520)
        self._intro.setStartValue(0.0)
        self._intro.setEndValue(1.0)
        self._intro.setEasingCurve(T.ease_out())
        self._intro.valueChanged.connect(self._set_opening)

    def play_intro(self) -> None:
        if not prefers_reduced_motion():
            self._intro.start()

    def _set_opening(self, value: object) -> None:
        self._opening = float(value)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        _draw_brand_mark(
            painter,
            QRectF(self.rect()),
            self._opening,
            T.palette_for(self),
        )


def ensure_brand_ico_file() -> Path:
    """Build a crisp multi-size Windows .ico (16..256px) so python.exe icon never shows."""
    ico_path = Path(__file__).resolve().parent / "icons" / "knapspot.ico"
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    if ico_path.exists() and ico_path.stat().st_size > 2048:
        return ico_path

    sizes = (16, 24, 32, 48, 64, 128, 256)
    png_blobs: list[tuple[int, bytes]] = []
    for sz in sizes:
        pix = QPixmap(sz, sz)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        _draw_brand_mark(
            p,
            QRectF(0.0, 0.0, float(sz), float(sz)),
            opening=1.0,
            for_app_icon=True,
        )
        p.end()

        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        pix.save(buf, "PNG")
        buf.close()
        png_blobs.append((sz, bytes(ba)))

    header = struct.pack("<HHH", 0, 1, len(png_blobs))
    offset = 6 + 16 * len(png_blobs)
    entries = bytearray()
    payload = bytearray()
    for sz, data in png_blobs:
        w_byte = 0 if sz >= 256 else sz
        h_byte = 0 if sz >= 256 else sz
        entries.extend(
            struct.pack("<BBBBHHII", w_byte, h_byte, 0, 0, 1, 32, len(data), offset)
        )
        payload.extend(data)
        offset += len(data)

    ico_path.write_bytes(bytes(header) + bytes(entries) + bytes(payload))
    return ico_path


def create_brand_window_icon(size: int = 32) -> QIcon:
    try:
        ico_path = ensure_brand_ico_file()
        icon = QIcon(str(ico_path))
        if not icon.isNull():
            return icon
    except Exception:
        pass
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(sz, sz)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        _draw_brand_mark(
            painter, QRectF(0.0, 0.0, float(sz), float(sz)), 1.0, for_app_icon=True
        )
        painter.end()
        icon.addPixmap(pixmap)
    return icon


_WIN32_HICON_CACHE: list[int] = []


def apply_win32_window_icon(hwnd: int) -> None:
    """Explicitly send WM_SETICON (ICON_BIG & ICON_SMALL) to override python.exe icon."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        ico_path = str(ensure_brand_ico_file())
        user32 = ctypes.windll.user32
        user32.LoadImageW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        h_big = user32.LoadImageW(None, ico_path, 1, 256, 256, 0x00000010)
        h_sml = user32.LoadImageW(None, ico_path, 1, 32, 32, 0x00000010)
        if h_big:
            _WIN32_HICON_CACHE.append(int(h_big))
            user32.SendMessageW(ctypes.c_void_p(hwnd), 0x0080, 1, int(h_big))
        if h_sml:
            _WIN32_HICON_CACHE.append(int(h_sml))
            user32.SendMessageW(ctypes.c_void_p(hwnd), 0x0080, 0, int(h_sml))
    except Exception:
        pass


# ── Action buttons (organic rising water) ────────────────────────────────
class OrganicWaterController(QObject):
    changed = Signal()

    def __init__(
        self,
        widget: QWidget,
        normal: tuple[str, str],
        inverted: tuple[str, str],
        rise_ms: int = 840,
        drain_ms: int = 720,
    ) -> None:
        super().__init__(widget)
        self._widget = widget
        self._normal_bg = QColor(normal[0])
        self._normal_fg = QColor(normal[1])
        self._inverted_bg = QColor(inverted[0])
        self._inverted_fg = QColor(inverted[1])
        self._rise_ms = rise_ms
        self._drain_ms = drain_ms

        rng = random.Random(id(self) ^ int(time.perf_counter_ns() & 0xFFFF))
        self._phases: tuple[float, float, float, float] = (
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
        )

        self._progress = 0.0
        self._last_progress = 0.0
        self._velocity_boost = 1.0
        self._clock_origin = time.perf_counter()
        self._slosh_origin = self._clock_origin
        self._slosh_initial = 0.0
        self._virtual_elapsed: float | None = None
        self._hovered = False

        self._anim = SmoothTween(self)
        self._anim.valueChanged.connect(self._set_progress)
        self._anim.finished.connect(self._on_anim_finished)

        widget.installEventFilter(self)

    def _get_progress(self) -> float:
        return self._progress

    def _set_progress(self, value: object) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        delta = abs(clamped - self._last_progress)
        self._last_progress = clamped
        self._velocity_boost = min(1.24, 0.88 + delta * 18.0)
        self._progress = clamped
        self._widget.update()
        self.changed.emit()

    progress = Property(float, _get_progress, _set_progress)

    @property
    def normal_bg(self) -> QColor:
        return self._normal_bg

    @property
    def normal_fg(self) -> QColor:
        return self._normal_fg

    @property
    def inverted_bg(self) -> QColor:
        return self._inverted_bg

    @property
    def inverted_fg(self) -> QColor:
        return self._inverted_fg

    def set_palette_pair(
        self, normal: tuple[str, str], inverted: tuple[str, str]
    ) -> None:
        self._normal_bg = QColor(normal[0])
        self._normal_fg = QColor(normal[1])
        self._inverted_bg = QColor(inverted[0])
        self._inverted_fg = QColor(inverted[1])
        self._widget.update()

    def set_virtual_state(
        self,
        progress: float,
        elapsed: float = 0.42,
        slosh_tilt: float = 3.5,
    ) -> None:
        self._anim.stop()
        HIGH_FPS_CLOCK.unregister(self)
        self._hovered = False
        self._virtual_elapsed = float(elapsed)
        self._slosh_initial = float(slosh_tilt)
        self._slosh_origin = 0.0
        self._progress = max(0.0, min(1.0, float(progress)))
        self._velocity_boost = 1.25
        self._widget.update()
        self.changed.emit()

    def current_water_paths(
        self, rect: QRectF
    ) -> tuple[QPainterPath, QPainterPath]:
        if self._virtual_elapsed is not None:
            elapsed = self._virtual_elapsed
            slosh_t = elapsed
        else:
            now = time.perf_counter()
            elapsed = now - self._clock_origin
            slosh_t = max(0.0, now - self._slosh_origin)

        damped_slosh = (
            self._slosh_initial
            * math.exp(-2.2 * slosh_t)
            * math.cos(4.1 * slosh_t)
        )
        return build_organic_water_paths(
            rect=rect,
            progress=self._progress,
            elapsed=elapsed,
            phases=self._phases,
            slosh_tilt=damped_slosh,
            turbulence_boost=self._velocity_boost,
        )

    def surge_press(self) -> None:
        if not self._widget.isEnabled():
            return
        self._virtual_elapsed = None
        self._slosh_initial = random.uniform(-4.5, 4.5)
        self._slosh_origin = time.perf_counter()
        if prefers_reduced_motion():
            self._set_progress(1.0)
            return
        self._anim.stop()
        self._anim.setDuration(220)
        self._anim.setEasingCurve(make_snappy_curve())
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if prefers_reduced_motion() or (
            not self._hovered and self._progress <= 0.002
        ):
            return False
        if self._hovered and self._progress >= 0.998:
            if now - self._slosh_origin > 1.2:
                return False
        self._widget.update()
        return True

    @Slot()
    def _on_anim_finished(self) -> None:
        if self._progress <= 0.002:
            HIGH_FPS_CLOCK.unregister(self)

    def _animate_to(self, target: float, rising: bool) -> None:
        self._virtual_elapsed = None
        self._anim.stop()
        if prefers_reduced_motion() or not self._widget.isEnabled():
            HIGH_FPS_CLOCK.unregister(self)
            self._set_progress(target if self._widget.isEnabled() else 0.0)
            return

        span = abs(target - self._progress)
        if span <= 0.002:
            self._set_progress(target)
            return

        base_ms = self._rise_ms if rising else self._drain_ms
        self._anim.setDuration(max(160, int(round(base_ms * (0.35 + 0.65 * span)))))
        self._anim.setEasingCurve(
            make_water_rise_curve() if rising else make_water_drain_curve()
        )
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(target)
        HIGH_FPS_CLOCK.register(self)
        self._anim.start()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._widget:
            etype = event.type()
            if etype == QEvent.Type.Enter and self._widget.isEnabled():
                self._hovered = True
                if self._progress <= 0.02:
                    self._phases = (
                        (self._phases[0] + random.uniform(0.4, 1.9)) % math.tau,
                        (self._phases[1] + random.uniform(0.5, 2.3)) % math.tau,
                        (self._phases[2] + random.uniform(0.7, 2.7)) % math.tau,
                        (self._phases[3] + random.uniform(0.9, 3.1)) % math.tau,
                    )
                w = max(1.0, float(self._widget.width()))
                if isinstance(event, QEnterEvent):
                    rel_x = event.position().x() / w - 0.5
                else:
                    rel_x = 0.0
                self._slosh_initial = -rel_x * 9.5 + random.uniform(-1.8, 1.8)
                self._slosh_origin = time.perf_counter()
                self._animate_to(1.0, rising=True)
            elif etype in (QEvent.Type.Leave, QEvent.Type.Hide):
                self._hovered = False
                self._slosh_initial = random.uniform(-3.2, 3.2)
                self._slosh_origin = time.perf_counter()
                self._animate_to(0.0, rising=False)
            elif (
                etype == QEvent.Type.EnabledChange
                and not self._widget.isEnabled()
            ):
                self._hovered = False
                HIGH_FPS_CLOCK.unregister(self)
                self._anim.stop()
                self._set_progress(0.0)
        return False


def animate_counter(
    label: QLabel,
    start_value: float,
    end_value: float,
    formatter: Callable[[float], str],
    duration: int = 680,
    parent: QWidget | None = None,
) -> SmoothTween | None:
    existing = getattr(label, "_active_counter_anim", None)
    if existing is not None and hasattr(existing, "stop"):
        existing.stop()

    if prefers_reduced_motion():
        label.setText(formatter(float(end_value)))
        return None

    anim = SmoothTween(parent or label)
    anim.setDuration(min(850, max(120, duration)))
    anim.setStartValue(float(start_value))
    anim.setEndValue(float(end_value))
    anim.setEasingCurve(QEasingCurve.Type.OutExpo)

    def _on_value(val: object) -> None:
        label.setText(formatter(float(val)))

    anim.valueChanged.connect(_on_value)
    anim.finished.connect(lambda: label.setText(formatter(float(end_value))))
    label._active_counter_anim = anim
    anim.start()
    return anim


class ShimmerSkeleton(QWidget):
    def __init__(
        self,
        bar_heights: tuple[int, ...] = (20, 9),
        bar_widths: tuple[float, ...] = (0.62, 0.80),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bar_heights = bar_heights
        self._bar_widths = bar_widths
        self._phase = 0.0
        self._active = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def start(self) -> None:
        self._active = True
        self.setVisible(True)
        if not prefers_reduced_motion():
            HIGH_FPS_CLOCK.register(self)
        self.update()

    def stop(self) -> None:
        self._active = False
        HIGH_FPS_CLOCK.unregister(self)
        self.setVisible(False)

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if not self._active or not self.isVisible() or prefers_reduced_motion():
            return False
        self._phase = (self._phase + 1.35 * dt) % 1.4
        self.update()
        return True

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        y_cursor = 2.0

        c_edge = QColor(pal.surface_raised)
        c_mid = QColor(pal.line_strong)

        center_x = (self._phase - 0.2) * w * 1.3
        grad = QLinearGradient(center_x - w * 0.35, 0, center_x + w * 0.35, 0)
        grad.setColorAt(0.0, c_edge)
        grad.setColorAt(0.5, c_mid)
        grad.setColorAt(1.0, c_edge)

        for bh, bw_ratio in zip(self._bar_heights, self._bar_widths):
            rect = QRectF(0.0, y_cursor, max(36.0, w * bw_ratio), float(bh))
            radius = min(6.0, bh / 2.0)
            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)
            painter.fillPath(path, c_edge if prefers_reduced_motion() else grad)
            y_cursor += bh + 7.0

        painter.end()


class InvertingPillButton(QPushButton):
    """Action button featuring true dual-layer refracted organic rising water."""

    def __init__(
        self,
        text: str = "",
        tone: str = "lime",
        pill_height: int = 36,
        sheen: bool = False,
        icon_name: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._pill_h = pill_height
        self._lift_room = 1
        self._scale = 1.0
        self._tone = tone
        self._icon_name = icon_name
        self._kb_focus = False
        self._synced_pal_key = ""

        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(pill_height + self._lift_room * 2)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        font_px = 12 if pill_height <= 30 else 13
        self.setFont(make_ui_font(font_px, QFont.Weight.DemiBold))

        pal = T.palette_for(self)
        normal, inverted = self._resolve_pair(tone, pal)
        self._water = OrganicWaterController(self, normal, inverted)
        self._synced_pal_key = pal.key

        self._scale_anim = SmoothTween(self)
        self._scale_anim.setDuration(100)
        self._scale_anim.setEasingCurve(make_snappy_curve())
        self._scale_anim.valueChanged.connect(self._on_scale_step)

    @staticmethod
    def _resolve_pair(
        tone: str, pal: T.WorkspacePalette
    ) -> tuple[tuple[str, str], tuple[str, str]]:
        if tone == "lime":
            return (
                (pal.accent, pal.accent_ink),
                (pal.cta_invert_bg, pal.cta_invert_fg),
            )
        if tone == "dark":
            base_bg = pal.surface_raised if pal.is_dark else pal.sunken
            return ((base_bg, pal.text), (pal.accent, pal.accent_ink))
        if tone == "dark_outline":
            base_bg = pal.surface if pal.is_dark else pal.sunken
            return ((base_bg, pal.text_soft), (pal.accent, pal.accent_ink))
        if tone == "ghost":
            return ((pal.sunken, pal.muted), (pal.surface_raised, pal.text))
        if tone == "warning":
            return ((T.WARNING, "#190E04"), (pal.cta_invert_bg, T.WARNING))
        return (
            (pal.accent, pal.accent_ink),
            (pal.cta_invert_bg, pal.cta_invert_fg),
        )

    def _ensure_theme_synced(self) -> T.WorkspacePalette:
        pal = T.palette_for(self)
        if self._synced_pal_key != pal.key:
            self._synced_pal_key = pal.key
            normal, inverted = self._resolve_pair(self._tone, pal)
            self._water.set_palette_pair(normal, inverted)
        return pal

    @property
    def water(self) -> OrganicWaterController:
        self._ensure_theme_synced()
        return self._water

    def setText(self, text: str) -> None:
        super().setText(text)
        self.updateGeometry()
        self.update()

    def set_glyph(self, name: str) -> None:
        if self._icon_name != name:
            self._icon_name = name
            self.updateGeometry()
            self.update()

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def sizeHint(self) -> QSize:
        if not self.text() and self._icon_name:
            return QSize(self._pill_h + 2, self._pill_h + self._lift_room * 2)
        fm = self.fontMetrics()
        icon_extra = 19 if self._icon_name else 0
        pad_x = 28 if self._pill_h >= 36 else 20
        return QSize(
            max(58, fm.horizontalAdvance(self.text()) + pad_x + icon_extra),
            self._pill_h + self._lift_room * 2,
        )

    def set_tone(self, tone: str) -> None:
        if tone == self._tone:
            return
        self._tone = tone
        pal = T.palette_for(self)
        self._synced_pal_key = pal.key
        normal, inverted = self._resolve_pair(tone, pal)
        self._water.set_palette_pair(normal, inverted)

    @Slot(object)
    def _on_scale_step(self, val: object) -> None:
        self._scale = float(val)
        self.update()

    def focusInEvent(self, event) -> None:
        self._kb_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
        )
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        self._kb_focus = False
        super().focusOutEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._water.surge_press()
            if not prefers_reduced_motion():
                self._scale_anim.stop()
                self._scale_anim.setStartValue(self._scale)
                self._scale_anim.setEndValue(0.98)
                self._scale_anim.start()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if not prefers_reduced_motion():
                self._scale_anim.stop()
                self._scale_anim.setStartValue(self._scale)
                self._scale_anim.setEndValue(1.0)
                self._scale_anim.start()
        super().mouseReleaseEvent(event)

    def _draw_content(
        self, painter: QPainter, rect: QRectF, fg: QColor
    ) -> None:
        painter.setFont(self.font())
        painter.setPen(fg)
        if self._icon_name and not self.text():
            ico = create_minimal_icon(self._icon_name, fg.name(), 14)
            pix = ico.pixmap(14, 14)
            painter.drawPixmap(
                int(rect.center().x() - 7.0),
                int(rect.center().y() - 7.0),
                pix,
            )
        elif self._icon_name:
            ico = create_minimal_icon(self._icon_name, fg.name(), 14)
            pix = ico.pixmap(14, 14)
            fm = self.fontMetrics()
            total_w = 14 + 6 + fm.horizontalAdvance(self.text())
            start_x = rect.center().x() - total_w / 2.0
            painter.drawPixmap(
                int(start_x),
                int(rect.center().y() - 7.0),
                pix,
            )
            t_rect = QRectF(
                start_x + 20.0,
                rect.top(),
                rect.right() - (start_x + 20.0),
                rect.height(),
            )
            painter.drawText(
                t_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self.text(),
            )
        else:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())

    def paintEvent(self, event) -> None:
        pal = self._ensure_theme_synced()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if not self.isEnabled():
            painter.setOpacity(0.38)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        if abs(self._scale - 1.0) > 1e-4:
            painter.translate(cx, cy)
            painter.scale(self._scale, self._scale)
            painter.translate(-cx, -cy)

        rect = QRectF(
            1.0,
            float(self._lift_room),
            float(self.width()) - 2.0,
            float(self._pill_h),
        )
        radius = rect.height() / 2.0
        pill_path = QPainterPath()
        pill_path.addRoundedRect(rect, radius, radius)

        painter.save()
        painter.setClipPath(pill_path)
        painter.fillPath(pill_path, self._water.normal_bg)
        self._draw_content(painter, rect, self._water.normal_fg)
        painter.restore()

        p = self._water.progress
        ar, ag, ab = pal.accent_rgb
        if p > 0.002:
            if prefers_reduced_motion():
                painter.save()
                painter.setClipPath(pill_path)
                painter.setOpacity(p * painter.opacity())
                painter.fillPath(pill_path, self._water.inverted_bg)
                self._draw_content(painter, rect, self._water.inverted_fg)
                painter.restore()
            else:
                water_body, meniscus = self._water.current_water_paths(rect)
                if not water_body.isEmpty():
                    painter.save()
                    painter.setClipPath(pill_path)
                    painter.setClipPath(water_body, Qt.ClipOperation.IntersectClip)
                    painter.fillPath(pill_path, self._water.inverted_bg)
                    self._draw_content(painter, rect, self._water.inverted_fg)
                    painter.restore()

                    if not meniscus.isEmpty() and 0.02 < p < 0.98:
                        painter.save()
                        painter.setClipPath(pill_path)
                        crest_c = (
                            QColor(ar, ag, ab, 145)
                            if self._tone == "lime"
                            else QColor(255, 255, 255, 160)
                        )
                        painter.setPen(QPen(crest_c, 1.15))
                        painter.drawPath(meniscus)
                        painter.restore()

        accent_q = QColor(pal.accent if pal.is_dark else "#6EC21D")
        if self._tone in ("dark_outline", "dark"):
            border_c = lerp_color(QColor(pal.line_strong), accent_q, p)
            painter.setPen(QPen(border_c, 1.0))
            painter.drawPath(pill_path)
        elif self._tone == "lime" and p > 0.02:
            border_c = QColor(pal.cta_invert_fg)
            border_c.setAlphaF(min(1.0, p * 1.1))
            painter.setPen(QPen(border_c, 1.2))
            painter.drawPath(pill_path)
        elif self._tone == "warning" and p > 0.02:
            border_c = QColor(T.WARNING)
            border_c.setAlphaF(min(1.0, p * 1.1))
            painter.setPen(QPen(border_c, 1.2))
            painter.drawPath(pill_path)

        if self._kb_focus and self.hasFocus() and self.isEnabled():
            focus_rect = rect.adjusted(2.5, 2.5, -2.5, -2.5)
            ring = QColor(accent_q)
            ring.setAlpha(160)
            painter.setPen(QPen(ring, 1.15))
            painter.drawRoundedRect(
                focus_rect, focus_rect.height() / 2.0, focus_rect.height() / 2.0
            )

        painter.end()


# ── Workspace stack & progress bar ───────────────────────────────────────
class FadeStackedWidget(QStackedWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def switch_fluid(self, target_index: int) -> None:
        if 0 <= target_index < self.count():
            self.setCurrentIndex(target_index)

    def reveal(self, *, reverse: bool = False, launch: bool = False) -> None:
        if not launch or prefers_reduced_motion():
            return
        cur = self.currentWidget()
        if cur is None:
            return
        eff = QGraphicsOpacityEffect(cur)
        cur.setGraphicsEffect(eff)
        fade = QPropertyAnimation(eff, b"opacity", cur)
        fade.setDuration(280)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(T.ease_out())
        fade.finished.connect(lambda: cur.setGraphicsEffect(None))
        cur._launch_fade = fade
        fade.start()


class AnimatedProgressBar(QWidget):
    def __init__(
        self,
        height: int = 5,
        accent_color: str | None = None,
        track_color: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._value = 0.0
        self._gloss_phase = -0.3
        self._pulse_t = 0.0
        self._running = False
        # Follow active workspace theme automatically unless a fixed non-theme hex was given
        self._follow_theme = accent_color in (None, T.PALETTES[0].accent, T.PALETTES[1].accent)
        self._custom_accent = QColor(accent_color) if (accent_color and not self._follow_theme) else None
        self._custom_track = QColor(track_color) if (track_color and not self._follow_theme) else None

        self._anim: SmoothTween | None = None
        self._pulse_up: SmoothTween | None = None
        self._pulse_down: SmoothTween | None = None

        self.setFixedHeight(height + 4)
        self.setMinimumWidth(60)

    def set_running(self, running: bool) -> None:
        self._running = running
        if running and not prefers_reduced_motion():
            self._gloss_phase = -0.3
            HIGH_FPS_CLOCK.register(self)
        else:
            HIGH_FPS_CLOCK.unregister(self)
        self.update()

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if not self._running or not self.isVisible() or prefers_reduced_motion():
            return False
        self._gloss_phase += 1.38 * dt
        if self._gloss_phase > 1.35:
            self._gloss_phase = -0.35
        self.update()
        return True

    def set_progress(
        self, fraction: float, animate: bool = True, duration: int = 340
    ) -> None:
        clamped = max(0.0, min(1.0, float(fraction)))
        if self._anim is not None:
            self._anim.stop()

        if (
            not animate
            or prefers_reduced_motion()
            or abs(clamped - self._value) < 1e-4
        ):
            self._value = clamped
            self.update()
            return

        anim = SmoothTween(self)
        anim.setDuration(duration)
        anim.setStartValue(self._value)
        anim.setEndValue(clamped)
        anim.setEasingCurve(T.ease_out())
        anim.valueChanged.connect(self._on_anim_step)
        self._anim = anim
        anim.start()

    def complete_with_pulse(self) -> None:
        self.set_running(False)
        self.set_progress(1.0, animate=True, duration=240)
        if prefers_reduced_motion():
            return

        if self._pulse_up is not None:
            self._pulse_up.stop()
        if self._pulse_down is not None:
            self._pulse_down.stop()

        up = SmoothTween(self)
        up.setDuration(150)
        up.setStartValue(0.0)
        up.setEndValue(1.0)
        up.setEasingCurve(QEasingCurve.Type.OutCubic)
        up.valueChanged.connect(self._on_pulse_step)

        down = SmoothTween(self)
        down.setDuration(220)
        down.setStartValue(1.0)
        down.setEndValue(0.0)
        down.setEasingCurve(T.ease_flow())
        down.valueChanged.connect(self._on_pulse_step)

        up.finished.connect(down.start)
        self._pulse_up = up
        self._pulse_down = down
        up.start()

    @Slot(object)
    def _on_anim_step(self, val: object) -> None:
        self._value = float(val)
        self.update()

    @Slot(object)
    def _on_pulse_step(self, val: object) -> None:
        self._pulse_t = float(val)
        self.update()

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        accent = self._custom_accent or QColor(pal.accent)
        track = self._custom_track or QColor(pal.line)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        v_inset = 2.0 - 1.0 * self._pulse_t
        rect = QRectF(
            0.0,
            v_inset,
            float(self.width()),
            float(self.height()) - 2.0 * v_inset,
        )
        radius = rect.height() / 2.0

        track_path = QPainterPath()
        track_path.addRoundedRect(rect, radius, radius)
        painter.fillPath(track_path, track)

        if self._value > 0.0:
            fill_w = max(rect.height(), rect.width() * self._value)
            fill_rect = QRectF(
                0.0, v_inset, min(rect.width(), fill_w), rect.height()
            )
            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, radius, radius)
            painter.fillPath(fill_path, accent)

            if self._running and not prefers_reduced_motion():
                painter.save()
                painter.setClipPath(fill_path)
                gx = fill_rect.left() + self._gloss_phase * fill_rect.width()
                gw = max(32.0, fill_rect.width() * 0.22)
                gloss = QLinearGradient(gx - gw, 0, gx + gw, 0)
                gloss.setColorAt(0.0, QColor(255, 255, 255, 0))
                gloss.setColorAt(0.5, QColor(255, 255, 255, 120))
                gloss.setColorAt(1.0, QColor(255, 255, 255, 0))
                painter.fillRect(fill_rect, gloss)
                painter.restore()

        painter.end()


# ── Data table ───────────────────────────────────────────────────────────
class _BentoTableDelegate(QStyledItemDelegate):
    def __init__(self, table: "BentoTableWidget") -> None:
        super().__init__(table)
        self._table = table

    def sizeHint(
        self, option: QStyleOptionViewItem, index
    ) -> QSize:
        base = super().sizeHint(option, index)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        font = index.data(Qt.ItemDataRole.FontRole) or option.font
        fm = QFontMetrics(font)
        dot_extra = 16 if (index.column() == 0 and index.data(Qt.ItemDataRole.UserRole)) else 0
        return QSize(fm.horizontalAdvance(text) + 24 + dot_extra, max(base.height(), 36))

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index,
    ) -> None:
        pal = T.palette_for(self._table)
        r, g, b = pal.accent_rgb
        row = index.row()
        is_winner = row == self._table.winner_row
        hover_t = self._table.row_hover_progress(row)
        cell = QRectF(option.rect)

        base = QColor(pal.surface)
        alt = lerp_color(
            base, QColor(pal.surface_raised), 0.36 if pal.is_dark else 0.26
        )
        row_bg = alt if row % 2 else base
        hover_bg = QColor(pal.surface_raised)
        fg = lerp_color(QColor(pal.text), QColor(pal.row_hover_fg), hover_t)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(cell, lerp_color(row_bg, hover_bg, hover_t))

        if is_winner and self._table.wash_progress > 0.01:
            reveal_w = self._table.viewport().width() * self._table.wash_progress
            clip = QRectF(0.0, cell.top(), reveal_w, cell.height()).intersected(
                cell
            )
            if not clip.isEmpty():
                painter.save()
                painter.setClipRect(clip)
                painter.fillRect(cell, QColor(r, g, b, 24 if pal.is_dark else 38))
                if index.column() == 0:
                    bar = QRectF(
                        cell.left(), cell.top() + 5.0, 3.0, cell.height() - 10.0
                    )
                    bar_p = QPainterPath()
                    bar_p.addRoundedRect(bar, 1.5, 1.5)
                    painter.fillPath(bar_p, QColor(pal.accent))
                painter.restore()
            fg = QColor(pal.text) if index.column() == 0 else QColor(pal.accent_text)

        elif hover_t > 0.03 and index.column() == 0:
            bar = QRectF(
                cell.left(),
                cell.top() + cell.height() * (0.5 - 0.28 * hover_t),
                2.5,
                cell.height() * 0.56 * hover_t,
            )
            bar_p = QPainterPath()
            bar_p.addRoundedRect(bar, 1.25, 1.25)
            c = QColor(r, g, b, int(round(175 * hover_t)))
            painter.fillPath(bar_p, c)

        painter.setPen(QPen(QColor(pal.line), 1.0))
        painter.drawLine(
            QPointF(cell.left(), cell.bottom()),
            QPointF(cell.right(), cell.bottom()),
        )

        dot_color_str = index.data(Qt.ItemDataRole.UserRole) if index.column() == 0 else None
        left_pad = 11.0 if (is_winner and index.column() == 0) else 9.0
        if isinstance(dot_color_str, str) and dot_color_str:
            dot_p = QPainterPath()
            dot_p.addEllipse(
                QRectF(cell.left() + left_pad, cell.center().y() - 3.5, 7.0, 7.0)
            )
            painter.fillPath(dot_p, QColor(dot_color_str))
            left_pad += 15.0

        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        font = index.data(Qt.ItemDataRole.FontRole) or option.font
        align = index.data(Qt.ItemDataRole.TextAlignmentRole)
        if align is None:
            align = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        custom_fg = index.data(Qt.ItemDataRole.ForegroundRole)
        if custom_fg is not None and not is_winner and hover_t < 0.4:
            fg = custom_fg.color()

        painter.setFont(font)
        painter.setPen(fg)
        text_rect = cell.adjusted(left_pad, 0.0, -9.0, 0.0)
        fm = painter.fontMetrics()
        elided = fm.elidedText(
            text, Qt.TextElideMode.ElideRight, max(20, int(text_rect.width()))
        )
        painter.drawText(text_rect, int(align), elided)
        painter.restore()


class _RowHoverAnim(QObject):
    def __init__(self, row: int, table: "BentoTableWidget") -> None:
        super().__init__(table)
        self._row = row
        self._table = table
        self._progress = 0.0
        self._anim = SmoothTween(self)
        self._anim.setDuration(T.MS_FAST)
        self._anim.setEasingCurve(T.ease_out())
        self._anim.valueChanged.connect(self._set_progress)
        self._anim.finished.connect(self._on_finished)

    def _get_progress(self) -> float:
        return self._progress

    def _set_progress(self, value: object) -> None:
        self._progress = float(value)
        self._table.viewport().update()

    progress = Property(float, _get_progress, _set_progress)

    def animate_to(self, target: float) -> None:
        self._anim.stop()
        if prefers_reduced_motion():
            self._set_progress(target)
            self._on_finished()
            return
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(target)
        self._anim.start()

    @Slot()
    def _on_finished(self) -> None:
        if self._progress <= 0.001:
            self._table._cleanup_row_anim(self._row)


class BentoTableWidget(QTableWidget):
    def __init__(
        self,
        rows: int = 0,
        columns: int = 0,
        dark_surface: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(rows, columns, parent)
        self.dark_surface = True
        self.setObjectName("DarkTable")
        self.horizontalHeader().setObjectName("DarkHeader")
        self.horizontalHeader().setHighlightSections(False)
        self.refresh_theme()

        self.winner_row: int = -1
        self.wash_progress: float = 0.0
        self._wash_anim: QVariantAnimation | None = None

        self._hovered_row: int = -1
        self._row_anims: dict[int, _RowHoverAnim] = {}

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.viewport().installEventFilter(self)
        self.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.setItemDelegate(_BentoTableDelegate(self))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_theme()

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        vp = QPainter(self.viewport())
        vp.fillRect(event.rect(), QColor(pal.surface))
        vp.end()
        super().paintEvent(event)

    def refresh_theme(self) -> None:
        pal = T.palette_for(self)
        self.horizontalHeader().setStyleSheet(
            f"QHeaderView {{ background: {pal.surface}; border: none; }}"
            f"QHeaderView::section {{ background: {pal.surface}; color: {pal.muted};"
            f"border: none; border-bottom: 1px solid {pal.line};"
            "padding: 7px 9px; font-size: 11px; font-weight: 700; }"
        )
        self.viewport().update()

    def row_hover_progress(self, row: int) -> float:
        state = self._row_anims.get(row)
        return state.progress if state is not None else 0.0

    def _cleanup_row_anim(self, row: int) -> None:
        if row != self._hovered_row:
            state = self._row_anims.pop(row, None)
            if state is not None:
                state.deleteLater()

    def _set_hovered_row(self, new_row: int) -> None:
        if new_row == self._hovered_row:
            return
        old_row = self._hovered_row
        self._hovered_row = new_row
        if old_row >= 0 and old_row in self._row_anims:
            self._row_anims[old_row].animate_to(0.0)
        if new_row >= 0:
            state = self._row_anims.get(new_row)
            if state is None:
                state = _RowHoverAnim(new_row, self)
                self._row_anims[new_row] = state
            state.animate_to(1.0)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.viewport():
            if event.type() == QEvent.Type.MouseMove:
                pos = event.position().toPoint()
                self._set_hovered_row(self.rowAt(pos.y()))
            elif event.type() == QEvent.Type.Leave:
                self._set_hovered_row(-1)
        return super().eventFilter(watched, event)

    def animate_winner_row(self, row: int) -> None:
        self.winner_row = row
        if self._wash_anim is not None:
            self._wash_anim.stop()

        if row < 0 or prefers_reduced_motion():
            self.wash_progress = 1.0 if row >= 0 else 0.0
            self.viewport().update()
            return

        self.wash_progress = 0.0
        anim = SmoothTween(self)
        anim.setDuration(480)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(T.ease_out())
        anim.valueChanged.connect(self._on_wash_step)
        self._wash_anim = anim
        anim.start()

    @Slot(object)
    def _on_wash_step(self, val: object) -> None:
        self.wash_progress = float(val)
        if 0 <= self.winner_row < self.rowCount() and self.columnCount() > 0:
            r0 = self.visualRect(self.model().index(self.winner_row, 0))
            r1 = self.visualRect(
                self.model().index(self.winner_row, self.columnCount() - 1)
            )
            self.viewport().update(r0.united(r1))
        else:
            self.viewport().update()


# ── Stylized Window Controls & Left Floating Icon Navbar Buttons ─────────
class StylizedWindowButton(QPushButton):
    """Bespoke tactile capsule window control (minimize / maximize / close)."""

    clicked_at = Signal(QPointF)

    def __init__(
        self,
        kind: str,
        tooltip: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._kind = kind
        self._maximized = False
        self._hover = 0.0
        self._press_scale = 1.0
        self.last_press_global: QPointF | None = None

        self.setFixedSize(32, 28)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(tooltip)
        self.setToolTip(tooltip)

        self._hover_anim = SmoothTween(self)
        self._hover_anim.setDuration(220)
        self._hover_anim.setEasingCurve(T.ease_out())
        self._hover_anim.valueChanged.connect(self._on_hover_val)

        # Organic rising water hover on ALL stylized window buttons (minimize, maximize, close)
        self._synced_pal_key = ""
        self._water = OrganicWaterController(
            self,
            normal=("#00000000", "#888888"),
            inverted=(T.DANGER if kind == "close" else T.LIME, "#FFFFFF"),
            rise_ms=480,
            drain_ms=400,
        )
        self.clicked.connect(self._emit_clicked_at)

    def set_maximized_state(self, maximized: bool) -> None:
        if self._maximized != maximized:
            self._maximized = maximized
            self.update()

    def center_global(self) -> QPointF:
        return QPointF(self.mapToGlobal(self.rect().center()))

    @Slot()
    def _emit_clicked_at(self) -> None:
        pt = self.last_press_global or self.center_global()
        self.last_press_global = None
        self.clicked_at.emit(pt)

    @Slot(object)
    def _on_hover_val(self, val: object) -> None:
        self._hover = float(val)
        self.update()

    def enterEvent(self, event) -> None:
        self._hover_anim.stop()
        if prefers_reduced_motion():
            self._hover = 1.0
            self.update()
        else:
            self._hover_anim.setStartValue(self._hover)
            self._hover_anim.setEndValue(1.0)
            self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_anim.stop()
        if prefers_reduced_motion():
            self._hover = 0.0
            self.update()
        else:
            self._hover_anim.setStartValue(self._hover)
            self._hover_anim.setEndValue(0.0)
            self._hover_anim.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_press_global = event.globalPosition()
            self._press_scale = 0.91
            if self._water is not None:
                self._water.surge_press()
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._press_scale = 1.0
        self.update()
        super().mouseReleaseEvent(event)

    def _draw_glyph(
        self, painter: QPainter, rect: QRectF, color: QColor, t: float
    ) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        pen = QPen(color, 1.75)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if self._kind == "minimize":
            # Tactile capsule bar that gently settles downward on hover
            half_w = 4.6 + 1.1 * t
            y_bar = cy + 1.0 + 1.4 * t
            painter.drawLine(QPointF(cx - half_w, y_bar), QPointF(cx + half_w, y_bar))
            if t > 0.08:
                dot_c = QColor(color)
                dot_c.setAlphaF(0.45 * t)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(dot_c)
                painter.drawEllipse(QPointF(cx, cy - 2.8), 1.35, 1.35)

        elif self._kind == "maximize":
            if self._maximized:
                # Dual offset rounded panes for Restore
                front = QRectF(cx - 4.4, cy - 2.6, 7.2, 7.2)
                painter.drawRoundedRect(front, 1.8, 1.8)
                back = QPainterPath()
                back.moveTo(cx - 1.8, cy - 2.6)
                back.lineTo(cx - 1.8, cy - 4.5)
                back.lineTo(cx + 4.6, cy - 4.5)
                back.lineTo(cx + 4.6, cy + 1.8)
                back.lineTo(cx + 2.8, cy + 1.8)
                painter.drawPath(back)
            else:
                # Stylized expanding 4-corner viewfinder brackets
                s = 4.2 + 1.15 * t
                arm = 2.7
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        px, py = cx + sx * s, cy + sy * s
                        painter.drawLine(
                            QPointF(px, py), QPointF(px - sx * arm, py)
                        )
                        painter.drawLine(
                            QPointF(px, py), QPointF(px, py - sy * arm)
                        )

        else:  # close
            s = 4.1 - 0.35 * t
            painter.drawLine(QPointF(cx - s, cy - s), QPointF(cx + s, cy + s))
            painter.drawLine(QPointF(cx + s, cy - s), QPointF(cx - s, cy + s))

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        if self._synced_pal_key != pal.key and self._kind != "close" and self._water is not None:
            self._synced_pal_key = pal.key
            self._water.set_palette_pair(
                ("#00000000", pal.muted), (pal.accent, pal.accent_ink)
            )
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx, cy = self.width() / 2.0, self.height() / 2.0
        if abs(self._press_scale - 1.0) > 1e-3:
            painter.translate(cx, cy)
            painter.scale(self._press_scale, self._press_scale)
            painter.translate(-cx, -cy)

        rect = QRectF(2.0, 2.0, self.width() - 4.0, self.height() - 4.0)
        radius = rect.height() / 2.0
        pill = QPainterPath()
        pill.addRoundedRect(rect, radius, radius)

        t = self._hover
        idle_fg = QColor(pal.text_soft if pal.is_dark else pal.muted)

        is_close = self._kind == "close"
        fill_c = QColor(T.DANGER) if is_close else QColor(pal.accent)
        submerged_fg = QColor("#FFFFFF") if is_close else QColor(pal.accent_ink)

        if t > 0.01:
            r, g, b = (239, 75, 70) if is_close else pal.accent_rgb
            base_bg = QColor(r, g, b, int(round((28 if pal.is_dark else 22) * t)))
            painter.fillPath(pill, base_bg)

        hover_tint = QColor(T.DANGER) if is_close else QColor(pal.accent_text if not pal.is_dark else pal.accent)
        self._draw_glyph(painter, rect, lerp_color(idle_fg, hover_tint, 0.72 * t), t)

        if self._water is not None:
            wp = self._water.progress
            if wp > 0.005:
                w_body, meniscus = self._water.current_water_paths(rect)
                if not w_body.isEmpty():
                    painter.save()
                    painter.setClipPath(pill)
                    painter.setClipPath(w_body, Qt.ClipOperation.IntersectClip)
                    painter.fillPath(pill, fill_c)
                    self._draw_glyph(painter, rect, submerged_fg, t)
                    painter.restore()
                    if not meniscus.isEmpty() and 0.03 < wp < 0.97:
                        painter.save()
                        painter.setClipPath(pill)
                        crest_c = (
                            QColor(255, 255, 255, 160)
                            if (is_close or pal.is_dark)
                            else QColor(32, 74, 12, 130)
                        )
                        painter.setPen(QPen(crest_c, 1.05))
                        painter.drawPath(meniscus)
                        painter.restore()

        painter.end()


class NavRailButton(QPushButton):
    """Circular icon button for the Dashboard V14 Left Floating Icon Navbar."""

    clicked_at = Signal(QPointF)
    hovered_changed = Signal(bool)

    def __init__(
        self,
        glyph: str,
        label_text: str,
        shortcut_hint: str = "",
        active: bool = False,
        danger: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._glyph = glyph
        self._label_text = label_text
        self._shortcut_hint = shortcut_hint
        self._sub_hint = ""
        self._active = active
        self._danger = danger
        self._warning = False
        self._hover = 0.0
        self.last_press_global: QPointF | None = None

        self.setFixedSize(38, 38)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(label_text)

        self._hover_anim = SmoothTween(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(T.ease_out())
        self._hover_anim.valueChanged.connect(self._on_hover_step)
        self.clicked.connect(self._emit_at)

    @property
    def glyph(self) -> str:
        return self._glyph

    @property
    def label_text(self) -> str:
        return self._label_text

    @property
    def shortcut_hint(self) -> str:
        return self._shortcut_hint

    @property
    def sub_hint(self) -> str:
        return self._sub_hint

    @property
    def is_active_orb(self) -> bool:
        return self._active

    @property
    def is_danger_orb(self) -> bool:
        return self._danger

    @property
    def is_warning_orb(self) -> bool:
        return self._warning

    def set_meta(
        self,
        label_text: str,
        shortcut_hint: str | None = None,
        glyph: str | None = None,
        warning: bool = False,
        sub_hint: str = "",
    ) -> None:
        changed = False
        if self._label_text != label_text:
            self._label_text = label_text
            self.setAccessibleName(label_text)
            changed = True
        if shortcut_hint is not None and self._shortcut_hint != shortcut_hint:
            self._shortcut_hint = shortcut_hint
            changed = True
        if glyph is not None and self._glyph != glyph:
            self._glyph = glyph
            changed = True
        if self._warning != warning:
            self._warning = warning
            changed = True
        if self._sub_hint != sub_hint:
            self._sub_hint = sub_hint
            changed = True
        if changed:
            self.update()

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if enabled
            else Qt.CursorShape.ArrowCursor
        )
        if not enabled:
            self._hover = 0.0
        self.update()

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self.update()

    def center_global(self) -> QPointF:
        return QPointF(self.mapToGlobal(self.rect().center()))

    @Slot()
    def _emit_at(self) -> None:
        pt = self.last_press_global or self.center_global()
        self.last_press_global = None
        self.clicked_at.emit(pt)

    @Slot(object)
    def _on_hover_step(self, val: object) -> None:
        self._hover = float(val)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_press_global = event.globalPosition()
        super().mousePressEvent(event)

    def enterEvent(self, event) -> None:
        self.hovered_changed.emit(True)
        if self.isEnabled():
            self._hover_anim.stop()
            if prefers_reduced_motion():
                self._hover = 1.0
                self.update()
            else:
                self._hover_anim.setStartValue(self._hover)
                self._hover_anim.setEndValue(1.0)
                self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hovered_changed.emit(False)
        self._hover_anim.stop()
        if prefers_reduced_motion():
            self._hover = 0.0
            self.update()
        else:
            self._hover_anim.setStartValue(self._hover)
            self._hover_anim.setEndValue(0.0)
            self._hover_anim.start()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.36)

        orb = QRectF(3.0, 3.0, self.width() - 6.0, self.height() - 6.0)
        orb_path = QPainterPath()
        orb_path.addEllipse(orb)

        if self._active:
            fill_c = QColor(pal.accent if pal.is_dark else "#111813")
            fg_hex = pal.accent_ink if pal.is_dark else "#FFFFFF"
            painter.fillPath(orb_path, fill_c)
        elif self._warning:
            warn_bg = QColor(T.WARNING)
            warn_bg.setAlpha(42 if self._hover < 0.2 else 68)
            painter.fillPath(orb_path, warn_bg)
            fg_hex = T.WARNING
        else:
            if self._hover > 0.02 and self.isEnabled():
                hov_c = (
                    QColor(239, 75, 70, int(round(42 * self._hover)))
                    if self._danger
                    else QColor(pal.surface_raised)
                )
                if not self._danger:
                    hov_c.setAlphaF(self._hover)
                painter.fillPath(orb_path, hov_c)
            if self._danger and self._hover > 0.25:
                fg_hex = T.DANGER
            else:
                fg_hex = pal.text if self._hover > 0.35 else pal.muted

        ico = create_minimal_icon(self._glyph, fg_hex, 16)
        pix = ico.pixmap(16, 16)
        painter.drawPixmap(
            int(self.width() / 2.0 - 8.0),
            int(self.height() / 2.0 - 8.0),
            pix,
        )
        painter.end()


class StudioToast(QWidget):
    """Non-blocking translucent frosted matte bottom-center feedback pill."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._text = ""
        self._tone = "accent"  # "accent" | "info" | "warning"
        self._progress = 0.0
        self._backdrop: QPixmap | None = None
        self._backdrop_is_dark: bool | None = None
        self._font = make_ui_font(12, QFont.Weight.DemiBold)

        self._anim = SmoothTween(self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(T.ease_out())
        self._anim.valueChanged.connect(self._on_step)
        self._anim.finished.connect(self._on_anim_done)

        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.timeout.connect(self._fade_out)
        self.hide()

    def show_message(
        self, text: str, tone: str = "accent", hold_ms: int = 2300
    ) -> None:
        if not text:
            return
        self._text = text
        self._tone = tone
        self._hold_timer.stop()
        self._anim.stop()

        fm = QFontMetrics(self._font)
        host = self.parentWidget()
        w = min(
            max(180, fm.horizontalAdvance(text) + 48),
            max(220, (host.width() if host else 800) - 80),
        )
        self.resize(w, 40)
        self.hide()
        if host is not None:
            final_x = max(12, (host.width() - w) // 2)
            final_y = max(12, host.height() - 40 - 22)
            cur_dark = T.palette_for(self).is_dark
            self._backdrop_is_dark = cur_dark
            self._backdrop = capture_frosted_backdrop(
                host,
                QRect(final_x, final_y, w, 40),
                blur_passes=3 if cur_dark else 2,
                downscale=2,
                is_dark=cur_dark,
                refract_radius=20.0,
            )
        self._reposition()
        self.show()
        self.raise_()

        if prefers_reduced_motion():
            self._progress = 1.0
            self.update()
        else:
            self._anim.setStartValue(max(0.15, self._progress))
            self._anim.setEndValue(1.0)
            self._anim.start()
        self._hold_timer.start(max(900, int(hold_ms)))

    def _reposition(self) -> None:
        host = self.parentWidget()
        if host is None:
            return
        x = (host.width() - self.width()) // 2
        slide_y = int(round((1.0 - self._progress) * 8.0))
        y = host.height() - self.height() - 22 + slide_y
        self.move(max(12, x), max(12, y))

    @Slot()
    def _fade_out(self) -> None:
        self._anim.stop()
        if prefers_reduced_motion():
            self._progress = 0.0
            self.hide()
            return
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(0.0)
        self._anim.start()

    @Slot(object)
    def _on_step(self, val: object) -> None:
        self._progress = float(val)
        self._reposition()
        self.update()

    @Slot()
    def _on_anim_done(self) -> None:
        if self._progress <= 0.01:
            self._backdrop = None
            self.hide()

    def paintEvent(self, event) -> None:
        if self._progress <= 0.01:
            return
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(min(1.0, self._progress))

        rect = QRectF(1.5, 1.0, float(self.width()) - 3.5, float(self.height()) - 4.0)
        active_backdrop = (
            self._backdrop if self._backdrop_is_dark == pal.is_dark else None
        )
        paint_frosted_matte_shell(
            painter,
            rect=rect,
            radius=rect.height() / 2.0,
            pal=pal,
            backdrop=active_backdrop,
            tint_alpha_dark=165,
            tint_alpha_light=68,
        )

        if self._tone == "warning":
            dot_c = QColor(T.WARNING)
        elif self._tone == "info":
            dot_c = QColor(pal.muted)
        else:
            dot_c = QColor(pal.accent_text if not pal.is_dark else "#A6EE46")

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_c)
        painter.drawEllipse(QPointF(18.0, rect.center().y()), 3.6, 3.6)

        painter.setFont(self._font)
        painter.setPen(QColor(pal.text))
        t_rect = QRectF(29.0, rect.top(), rect.width() - 42.0, rect.height())
        elided = painter.fontMetrics().elidedText(
            self._text, Qt.TextElideMode.ElideRight, int(t_rect.width())
        )
        painter.drawText(
            t_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        painter.end()

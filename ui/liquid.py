"""Liquid components: everything that borrows the run button's rising water.

The water always stands for something measurable — a knapsack filling up or a
run making progress — so it only moves when that quantity changes and settles
to a still surface afterwards.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from ui import theme as T
from ui.animations import (
    HIGH_FPS_CLOCK,
    SmoothTween,
    build_organic_water_paths,
    lerp_color,
    make_ui_font,
    prefers_reduced_motion,
)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_nav_glyph(
    painter: QPainter, glyph: str, center: QPointF, color: QColor
) -> None:
    pen = QPen(color, 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    cx, cy = center.x(), center.y()
    bars: tuple[tuple[float, float, float], ...]
    if glyph == "bench":
        bars = ((-4.5, 4.0, -0.5), (0.0, 4.0, -4.5), (4.5, 4.0, -2.5))
    elif glyph == "audio":
        bars = (
            (-4.5, 2.2, -2.2),
            (-1.5, 4.5, -4.5),
            (1.5, 3.2, -3.2),
            (4.5, 1.6, -1.6),
        )
    else:
        return
    for dx, y_from, y_to in bars:
        painter.drawLine(QPointF(cx + dx, cy + y_from), QPointF(cx + dx, cy + y_to))


# ── Segmented control ────────────────────────────────────────────────────
class _SegmentHit(QPushButton):
    """Invisible hit target; the parent paints labels so they can be clipped."""

    def __init__(self, label: str, height: int, pad: int, glyph: bool, parent: QWidget) -> None:
        super().__init__(label, parent)
        self._pad = pad
        self._glyph = glyph
        self._kb_focus = False
        self.hovered = False
        self.last_press_global: QPointF | None = None
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(height)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(make_ui_font(12, QFont.Weight.DemiBold))
        self.setAccessibleName(label)

    def sizeHint(self) -> QSize:
        glyph_w = 19 if self._glyph else 0
        return QSize(
            self.fontMetrics().horizontalAdvance(self.text()) + self._pad + glyph_w,
            self.height(),
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_press_global = event.globalPosition()
        super().mousePressEvent(event)

    def enterEvent(self, event) -> None:
        self.hovered = True
        self.parentWidget().update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hovered = False
        self.parentWidget().update()
        super().leaveEvent(event)

    def focusInEvent(self, event) -> None:
        self._kb_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
        )
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:
        self._kb_focus = False
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        if not (self._kb_focus and self.hasFocus() and self.isEnabled()):
            return
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ring = QColor(pal.accent)
        ring.setAlpha(170)
        painter.setPen(QPen(ring, 1.2))
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        radius = min(rect.height() / 2.0, 8.0)
        painter.drawRoundedRect(rect, radius, radius)
        painter.end()


class LiquidSegmented(QWidget):
    """Segmented control whose thumb travels like a drop of liquid.

    The leading edge runs ahead of the trailing edge, so the thumb stretches
    toward its target and gathers itself on arrival. Labels are painted twice
    and clipped by the thumb, which keeps their colour change locked to its
    edge instead of fading on a separate timer.
    """

    selection_changed = Signal(object)
    selection_changed_at = Signal(object, QPointF)

    def __init__(
        self,
        items: list[tuple[str, Any]],
        initial_value: Any = None,
        accent: bool = False,
        expanding: bool = False,
        chip_height: int = 28,
        glyphs: tuple[str, ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._accent = accent
        self._buttons: list[_SegmentHit] = []
        self._values: list[Any] = []
        self._glyphs = glyphs
        self._index = 0
        self._thumb = QRectF()
        self._from = QRectF()
        self._to = QRectF()
        self._lead = T.ease_out()
        self._trail = T.ease_flow()

        self._slide = SmoothTween(self)
        self._slide.setStartValue(0.0)
        self._slide.setEndValue(1.0)
        self._slide.setDuration(380)
        self._slide.valueChanged.connect(self._on_slide)

        pad = 4 if accent else 3
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding if expanding else QSizePolicy.Policy.Maximum,
            QSizePolicy.Policy.Fixed,
        )
        self.setFixedHeight(chip_height + pad * 2)

        row = QHBoxLayout(self)
        row.setContentsMargins(pad, pad, pad, pad)
        row.setSpacing(2)
        for idx, (label, value) in enumerate(items):
            button = _SegmentHit(
                label,
                chip_height,
                pad=30 if accent else 18,
                glyph=idx < len(glyphs) and bool(glyphs[idx]),
                parent=self,
            )
            if expanding:
                button.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
                )
            button.clicked.connect(
                lambda checked=False, i=idx: self._on_hit_clicked(i)
            )
            self._buttons.append(button)
            self._values.append(value)
            row.addWidget(button, 1 if expanding else 0)
            if initial_value is not None and value == initial_value:
                self._index = idx

    # -- public API ------------------------------------------------------
    def current_value(self) -> Any:
        if 0 <= self._index < len(self._values):
            return self._values[self._index]
        return None

    def set_value(self, value: Any, emit: bool = False, animate: bool = True) -> None:
        if value in self._values:
            self.set_index(self._values.index(value), emit=emit, animate=animate)
        else:
            self.clear_selection()

    def clear_selection(self) -> None:
        self._slide.stop()
        self._index = -1
        self._thumb = QRectF()
        self.update()

    def _on_hit_clicked(self, index: int) -> None:
        if not 0 <= index < len(self._buttons):
            return
        btn = self._buttons[index]
        press_pt = btn.last_press_global
        btn.last_press_global = None
        if press_pt is None:
            press_pt = QPointF(btn.mapToGlobal(btn.rect().center()))
        changed = index != self._index
        had_thumb = not self._thumb.isEmpty()
        self._index = index
        self._move_thumb(animate=changed and had_thumb)
        if changed:
            val = self._values[index]
            self.selection_changed_at.emit(val, press_pt)
            self.selection_changed.emit(val)

    def button_center_global(self, index: int) -> QPointF:
        if 0 <= index < len(self._buttons):
            btn = self._buttons[index]
            return QPointF(btn.mapToGlobal(btn.rect().center()))
        return QPointF(self.mapToGlobal(self.rect().center()))

    def set_index(self, index: int, emit: bool = False, animate: bool = True) -> None:
        if not 0 <= index < len(self._buttons):
            return
        changed = index != self._index
        had_thumb = not self._thumb.isEmpty()
        self._index = index
        self._move_thumb(animate=animate and changed and had_thumb)
        if emit and changed:
            val = self._values[index]
            self.selection_changed_at.emit(val, self.button_center_global(index))
            self.selection_changed.emit(val)

    def set_chips_enabled(self, enabled: bool) -> None:
        self.setEnabled(enabled)
        for button in self._buttons:
            button.setEnabled(enabled)
        self.update()

    def set_item_label(self, index: int, text: str) -> None:
        if 0 <= index < len(self._buttons):
            self._buttons[index].setText(text)
            self._buttons[index].updateGeometry()
            self.updateGeometry()
            QTimer.singleShot(0, lambda: self._move_thumb(animate=False))
            self.update()

    # -- thumb -----------------------------------------------------------
    def _target_rect(self) -> QRectF:
        if not 0 <= self._index < len(self._buttons):
            return QRectF()
        return QRectF(self._buttons[self._index].geometry())

    def _move_thumb(self, animate: bool) -> None:
        target = self._target_rect()
        self._slide.stop()
        if not animate or prefers_reduced_motion() or not self.isVisible():
            self._thumb = target
            self.update()
            return
        self._from = QRectF(self._thumb)
        self._to = target
        self._slide.start()

    @Slot(object)
    def _on_slide(self, value: object) -> None:
        t = float(value)
        lead = self._lead.valueForProgress(t)
        trail = self._trail.valueForProgress(t)
        moving_right = self._to.left() >= self._from.left()
        left_t, right_t = (trail, lead) if moving_right else (lead, trail)
        left = _lerp(self._from.left(), self._to.left(), left_t)
        right = _lerp(self._from.right(), self._to.right(), right_t)
        self._thumb = QRectF(left, self._to.top(), right - left, self._to.height())
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._move_thumb(animate=False)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, lambda: self._move_thumb(animate=False))

    # -- painting --------------------------------------------------------
    def _paint_labels(
        self, painter: QPainter, pal: T.WorkspacePalette, active: bool
    ) -> None:
        for idx, button in enumerate(self._buttons):
            rect = QRectF(button.geometry())
            if active:
                color = QColor(pal.accent_ink if self._accent else pal.text)
            elif button.hovered and self.isEnabled():
                color = QColor(pal.text)
            else:
                color = QColor(pal.muted)
            painter.setFont(button.font())
            glyph = self._glyphs[idx] if idx < len(self._glyphs) else ""
            if glyph:
                text_w = button.fontMetrics().horizontalAdvance(button.text())
                start = rect.center().x() - (13 + 6 + text_w) / 2.0
                draw_nav_glyph(
                    painter, glyph, QPointF(start + 5.5, rect.center().y()), color
                )
                painter.setPen(color)
                painter.drawText(
                    QRectF(start + 19.0, rect.top(), text_w + 4.0, rect.height()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    button.text(),
                )
            else:
                painter.setPen(color)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, button.text())

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.42)

        shell = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        shell_radius = shell.height() / 2.0 if self._accent else 11.0
        shell_path = QPainterPath()
        shell_path.addRoundedRect(shell, shell_radius, shell_radius)
        # Floating pill island on top bar uses surface (Pure White / Dark Card), inner controls use sunken
        shell_bg = pal.surface if self._accent else pal.sunken
        painter.fillPath(shell_path, QColor(shell_bg))
        painter.setPen(QPen(QColor(pal.line), 1.0))
        painter.drawPath(shell_path)

        self._paint_labels(painter, pal, active=False)

        if self._thumb.isEmpty() or not self.isEnabled():
            painter.end()
            return

        radius = self._thumb.height() / 2.0 if self._accent else 7.5
        thumb_path = QPainterPath()
        thumb_path.addRoundedRect(self._thumb, radius, radius)
        if self._accent:
            painter.fillPath(thumb_path, QColor(pal.accent))
        else:
            thumb_bg = pal.surface_raised if pal.is_dark else pal.surface
            painter.fillPath(thumb_path, QColor(thumb_bg))
            painter.setPen(QPen(QColor(pal.line_strong), 1.0))
            painter.drawPath(thumb_path)

        painter.setClipPath(thumb_path)
        self._paint_labels(painter, pal, active=True)
        painter.end()


# ── Shared 144–165+ FPS Liquid Clock & Botanical Vessel ─────────────────
_HEADROOM = 0.94


class _SharedVesselClock:
    """Thin adapter forwarding LiquidVessel & AlgoVesselCard onto HIGH_FPS_CLOCK."""

    def register(self, item: Any) -> None:
        HIGH_FPS_CLOCK.register(item)

    def unregister(self, item: Any) -> None:
        HIGH_FPS_CLOCK.unregister(item)


_VESSEL_CLOCK = _SharedVesselClock()


class LiquidVessel(QWidget):
    """Harmonious botanical liquid gauge (vertical capsule or horizontal pill bar)."""

    def __init__(
        self,
        color: str,
        size: QSize | None = QSize(36, 76),
        horizontal: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._horizontal = horizontal
        if size is not None:
            self.setFixedSize(size)
        elif horizontal:
            self.setFixedHeight(8)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._color = QColor(color)
        self._level = 0.0
        self._target = 0.0
        self._energy = 0.0
        self._agitated = False
        self._clock_origin = time.perf_counter()
        rng = random.Random(id(self))
        self._phases = (
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
        )

    def level(self) -> float:
        return self._level

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def set_level(self, level: float, animate: bool = True) -> None:
        target = max(0.0, min(1.0, float(level)))
        self._target = target
        delta = abs(target - self._level)
        if (
            not animate
            or delta < 0.002
            or prefers_reduced_motion()
            or not self.isVisible()
        ):
            self._level = target
            if not self._agitated:
                self._energy = 0.0
                _VESSEL_CLOCK.unregister(self)
            self.update()
            return

        self._energy = max(self._energy, min(1.0, 0.28 + 0.55 * delta))
        _VESSEL_CLOCK.register(self)

    def set_agitated(self, agitated: bool) -> None:
        self._agitated = agitated
        if agitated and not prefers_reduced_motion() and self.isVisible():
            self._energy = max(self._energy, 0.45)
            _VESSEL_CLOCK.register(self)
        self.update()

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if prefers_reduced_motion() or not self.isVisible():
            self._level = self._target
            self._energy = 0.0
            self.update()
            return False

        diff = self._target - self._level
        if abs(diff) > 0.0012:
            self._level += diff * (1.0 - math.exp(-6.2 * dt))
        else:
            self._level = self._target

        if self._agitated:
            self._energy += (0.52 - self._energy) * (1.0 - math.exp(-4.2 * dt))
        else:
            self._energy *= math.exp(-3.1 * dt)

        still_moving = (
            self._agitated
            or abs(self._target - self._level) > 0.0012
            or self._energy > 0.02
        )
        if not still_moving:
            self._level = self._target
            self._energy = 0.0
        self.update()
        return still_moving

    def hideEvent(self, event) -> None:
        _VESSEL_CLOCK.unregister(self)
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if (
            self._agitated
            or abs(self._target - self._level) > 0.002
            or self._energy > 0.025
        ):
            _VESSEL_CLOCK.register(self)

    def _vertical_surface(self, rect: QRectF) -> tuple[QPainterPath, QPainterPath]:
        shown = self._level * _HEADROOM
        y_base = rect.bottom() - shown * rect.height()
        elapsed = time.perf_counter() - self._clock_origin
        amp = min(2.0, rect.width() * 0.055) * self._energy
        if shown < 0.06:
            amp *= shown / 0.06
        width = rect.width()

        steps = 8
        pts: list[QPointF] = []
        for i in range(steps + 1):
            x = rect.left() + width * i / steps
            eta = 0.65 * math.sin(
                math.tau * x / (width * 1.3) + 2.0 * elapsed + self._phases[0]
            ) + 0.35 * math.sin(
                math.tau * x / (width * 0.68) - 3.1 * elapsed + self._phases[1]
            )
            pts.append(QPointF(x, y_base + amp * eta))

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
        body.lineTo(rect.right(), rect.bottom() + 2.0)
        body.lineTo(rect.left(), rect.bottom() + 2.0)
        body.closeSubpath()
        return body, surface

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)

        if self._horizontal:
            radius = rect.height() / 2.0
            track = QPainterPath()
            track.addRoundedRect(rect, radius, radius)
            painter.fillPath(track, QColor(pal.sunken if pal.is_dark else pal.line))

            if self._level > 0.004:
                fill_w = max(rect.height(), rect.width() * self._level)
                elapsed = time.perf_counter() - self._clock_origin
                if self._energy > 0.02:
                    fill_w += math.sin(2.6 * elapsed + self._phases[0]) * 2.5 * self._energy
                fill_w = max(rect.height(), min(rect.width(), fill_w))
                fill_r = QRectF(rect.left(), rect.top(), fill_w, rect.height())
                fill_p = QPainterPath()
                fill_p.addRoundedRect(fill_r, radius, radius)

                grad = QLinearGradient(fill_r.topLeft(), fill_r.topRight())
                c_start = lerp_color(self._color, QColor(pal.accent), 0.25)
                c_end = lerp_color(self._color, QColor("#FFFFFF"), 0.18 if pal.is_dark else 0.0)
                grad.setColorAt(0.0, c_start)
                grad.setColorAt(1.0, c_end)
                painter.fillPath(fill_p, grad)
            painter.end()
            return

        radius = min(rect.width() / 2.0, 12.0)
        tank = QPainterPath()
        tank.addRoundedRect(rect, radius, radius)
        painter.fillPath(tank, QColor(pal.sunken))

        painter.setPen(QPen(QColor(pal.line_strong), 1.0))
        for mark in (0.25, 0.5, 0.75):
            y = rect.bottom() - mark * _HEADROOM * rect.height()
            painter.drawLine(
                QPointF(rect.right() - 7.0, y), QPointF(rect.right() - 3.0, y)
            )

        if self._level > 0.004:
            body, surface = self._vertical_surface(rect)
            painter.save()
            painter.setClipPath(tank)
            fill = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
            top_c = QColor(self._color)
            top_c.setAlpha(242)
            bottom_c = lerp_color(self._color, QColor(pal.surface), 0.42)
            bottom_c.setAlpha(210)
            fill.setColorAt(0.0, top_c)
            fill.setColorAt(1.0, bottom_c)
            painter.fillPath(body, fill)
            crest = lerp_color(self._color, QColor("#FFFFFF"), 0.42)
            painter.setPen(QPen(crest, 1.25))
            painter.drawPath(surface)
            painter.restore()

        painter.setPen(QPen(QColor(pal.line_strong), 1.0))
        painter.drawPath(tank)
        painter.end()


# ── Algorithm Bento Card (Full-Card Post-Run Rising Water!) ──────────────
class AlgoVesselCard(QPushButton):
    """Botanical Bento stat card whose interior fills with rising water after running."""

    HEIGHT = 112
    hovered_changed = Signal(bool)
    double_clicked = Signal()

    def __init__(
        self,
        algo: T.Algo,
        interactive: bool = False,
        compact: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._algo = algo
        self._interactive = interactive
        self._compact = compact
        self._headline = "—"
        self._headline_small = True
        self._meta = ""
        self._detail = ""
        self._badge = ""
        self._winner = False
        self._selected = False
        self._has_result = False
        self._kb_focus = False
        self._hover = 0.0
        self._value = 0.0
        self._formatter: Callable[[float], str] | None = None

        # Full-card organic rising water state (used when compact=True)
        self._water_level = 0.0
        self._water_target = 0.0
        self._water_energy = 0.0
        self._water_agitated = False
        self._base_result_fill = 0.55
        self._slosh_init = 0.0
        self._slosh_origin = time.perf_counter()
        self._clock_origin = time.perf_counter()
        rng = random.Random(id(self) ^ int(time.perf_counter_ns() & 0xFFFF))
        self._card_phases: tuple[float, float, float, float] = (
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
            rng.uniform(0.0, math.tau),
        )

        if compact:
            self.setMinimumSize(156, 108)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
            self._vessel = None
        else:
            self.setFixedHeight(self.HEIGHT)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.setMinimumWidth(196)
            self._vessel = LiquidVessel(
                algo.color, size=QSize(34, 74), horizontal=False, parent=self
            )
            self._vessel.move(15, (self.HEIGHT - 74) // 2)

        self.setAccessibleName(algo.key)
        self.setFocusPolicy(
            Qt.FocusPolicy.TabFocus if interactive else Qt.FocusPolicy.NoFocus
        )

        self._hover_anim = SmoothTween(self)
        self._hover_anim.setDuration(T.MS_FAST)
        self._hover_anim.setEasingCurve(T.ease_out())
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self._count_anim = SmoothTween(self)
        self._count_anim.setDuration(680)
        self._count_anim.setEasingCurve(T.ease_out())
        self._count_anim.valueChanged.connect(self._on_count_step)

        # Pre-cached fonts for zero per-frame allocations at 165 FPS
        self._f_badge = make_ui_font(10, QFont.Weight.Bold)
        self._f_title = make_ui_font(12, QFont.Weight.DemiBold)
        self._f_val_sm = make_ui_font(15, QFont.Weight.Bold)
        self._f_val_lg = make_ui_font(22, QFont.Weight.Bold)
        self._f_meta = make_ui_font(11, QFont.Weight.Medium)
        self._f_detail = make_ui_font(11, QFont.Weight.Medium)

    def _set_card_water(
        self, target: float, animate: bool = True, agitated: bool = False
    ) -> None:
        clamped = max(0.0, min(0.94, float(target)))
        self._water_target = clamped
        self._water_agitated = agitated
        delta = abs(clamped - self._water_level)
        if (
            not animate
            or (delta < 0.002 and not agitated)
            or prefers_reduced_motion()
            or not self.isVisible()
        ):
            self._water_level = clamped
            if not agitated:
                self._water_energy = 0.0
                _VESSEL_CLOCK.unregister(self)
            self.update()
            return

        if delta > 0.06:
            self._slosh_init = random.uniform(-5.2, 5.2)
            self._slosh_origin = time.perf_counter()
        self._water_energy = max(self._water_energy, min(1.15, 0.38 + 0.85 * delta))
        _VESSEL_CLOCK.register(self)

    def _tick_high_fps(self, now: float, dt: float) -> bool:
        if prefers_reduced_motion() or not self.isVisible():
            self._water_level = self._water_target
            self._water_energy = 0.0
            self.update()
            return False

        diff = self._water_target - self._water_level
        if abs(diff) > 0.0010:
            # Frame-rate-independent calm rising water (~1.1s smooth rise at 165 FPS)
            self._water_level += diff * (1.0 - math.exp(-4.3 * dt))
        else:
            self._water_level = self._water_target

        if self._water_agitated:
            self._water_energy += (0.55 - self._water_energy) * (1.0 - math.exp(-4.2 * dt))
        else:
            self._water_energy *= math.exp(-2.3 * dt)

        still_active = (
            self._water_agitated
            or abs(self._water_target - self._water_level) > 0.0010
            or self._water_energy > 0.018
        )
        if not still_active:
            self._water_level = self._water_target
            self._water_energy = 0.0
        self.update()
        return still_active

    def hideEvent(self, event) -> None:
        _VESSEL_CLOCK.unregister(self)
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._compact and (
            self._water_agitated
            or abs(self._water_target - self._water_level) > 0.002
            or self._water_energy > 0.02
        ):
            _VESSEL_CLOCK.register(self)

    # -- state -----------------------------------------------------------
    def show_standby(self, headline: str, meta: str, detail: str = "") -> None:
        self._count_anim.stop()
        self._formatter = None
        self._value = 0.0
        self._headline, self._headline_small = headline, True
        self._meta, self._detail, self._badge = meta, detail, ""
        self._winner = self._selected = self._has_result = False
        if self._compact:
            self._set_card_water(0.0, animate=False, agitated=False)
        elif self._vessel is not None:
            self._vessel.set_agitated(False)
            self._vessel.set_level(0.0, animate=False)
        self._sync_cursor()
        self.update()

    def show_busy(
        self, headline: str, meta: str, level: float, active: bool = True
    ) -> None:
        self._count_anim.stop()
        self._formatter = None
        self._headline, self._headline_small = headline, True
        self._meta, self._detail, self._badge = meta, "", ""
        self._winner = self._selected = self._has_result = False
        if self._compact:
            # Gentle low ripple near the bottom while solving, leaving room for the post-run rise!
            low_lvl = (0.07 + 0.19 * max(0.0, min(1.0, level))) if active or level > 0 else 0.0
            self._set_card_water(low_lvl, animate=True, agitated=active)
        elif self._vessel is not None:
            self._vessel.set_agitated(active)
            self._vessel.set_level(level, animate=True)
        self._sync_cursor()
        self.update()

    def show_result(
        self,
        value: float,
        formatter: Callable[[float], str],
        meta: str,
        detail: str,
        fill: float,
        winner: bool,
    ) -> None:
        self._formatter = formatter
        self._headline_small = False
        self._meta, self._detail = meta, detail
        self._winner = winner
        self._badge = "Dẫn đầu" if winner else ""
        self._has_result = True
        self._base_result_fill = max(0.32, min(0.90, float(fill)))

        if self._compact:
            # Start from low base so every run visibly surges organic water up into the card!
            if self._water_level > 0.28:
                self._water_level = 0.12
            self._set_card_water(
                self._base_result_fill, animate=True, agitated=False
            )
        elif self._vessel is not None:
            self._vessel.set_agitated(False)
            self._vessel.set_level(fill, animate=True)
        self._sync_cursor()

        self._count_anim.stop()
        if prefers_reduced_motion() or not self.isVisible():
            self._value = float(value)
        else:
            self._count_anim.setStartValue(self._value)
            self._count_anim.setEndValue(float(value))
            self._count_anim.start()
        self._headline = formatter(self._value)
        self.update()

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            if self._compact and self._has_result:
                target_lvl = 0.84 if selected else min(0.58, self._base_result_fill)
                self._set_card_water(target_lvl, animate=True, agitated=False)
            self.update()

    def _sync_cursor(self) -> None:
        clickable = self._interactive and self._has_result
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if clickable
            else Qt.CursorShape.ArrowCursor
        )

    # -- interaction -----------------------------------------------------
    @Slot(object)
    def _on_hover_step(self, value: object) -> None:
        self._hover = float(value)
        if not self._compact and self._vessel is not None:
            lift = int(round(-2.5 * self._hover)) if self._interactive else 0
            self._vessel.move(15, (self.HEIGHT - 74) // 2 + lift)
        self.update()

    @Slot(object)
    def _on_count_step(self, value: object) -> None:
        self._value = float(value)
        if self._formatter is not None:
            self._headline = self._formatter(self._value)
        self.update()

    def _animate_hover(self, target: float) -> None:
        self._hover_anim.stop()
        if prefers_reduced_motion():
            self._hover = target
            self._on_hover_step(target)
            return
        self._hover_anim.setStartValue(self._hover)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def enterEvent(self, event) -> None:
        self.hovered_changed.emit(True)
        if self._interactive and self._has_result:
            if self._compact:
                self._water_energy = max(self._water_energy, 0.35)
                _VESSEL_CLOCK.register(self)
            self._animate_hover(1.0)
        elif self._has_result:
            self._animate_hover(0.65)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hovered_changed.emit(False)
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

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
        if not (self._interactive and self._has_result):
            event.ignore()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if not (self._interactive and self._has_result):
            event.ignore()
            return
        super().keyPressEvent(event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and not self.toolTip():
            return True
        return super().event(event)

    # -- painting --------------------------------------------------------
    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        lift_y = (-2.5 * self._hover) if self._interactive else 0.0
        top_pad = 3.0 if self._interactive else 0.75
        rect = QRectF(self.rect()).adjusted(
            0.75, top_pad + lift_y, -0.75, -0.75 + lift_y
        )
        path = QPainterPath()
        path.addRoundedRect(rect, T.RADIUS_CARD, T.RADIUS_CARD)

        is_hero = self._selected or (self._winner and not self._interactive)

        if self._compact:
            # 0. Opaque canvas corner fill so Qt skips repainting parent QSS subtrees!
            painter.fillRect(self.rect(), QColor(pal.bg_top))
            # 1. Clean dry Bento card surface
            base = QColor(pal.surface)
            hover_mix = self._hover * (0.55 if pal.is_dark else 0.30)
            painter.fillPath(
                path, lerp_color(base, QColor(pal.surface_raised), hover_mix)
            )

            left = 15.0
            right = rect.right() - 14.0
            width = max(10.0, right - left)
            has_two_sublines = bool(self._detail and width <= 195)

            # Dedicated unobstructed lower fluid basin strictly below all text lines!
            text_safe_bottom = rect.top() + (103.0 if has_two_sublines else 84.5)
            basin_top = min(rect.bottom() - 16.0, text_safe_bottom)
            basin_rect = QRectF(
                rect.left(),
                basin_top,
                rect.width(),
                max(16.0, rect.bottom() - basin_top),
            )

            # 2. Organic rising water inside the lower basin (never obscures text!)
            tint_c = QColor(pal.accent) if is_hero else QColor(self._algo.color)
            if self._water_level > 0.004:
                now = time.perf_counter()
                elapsed = now - self._clock_origin
                slosh_t = max(0.0, now - self._slosh_origin)
                slosh = (
                    self._slosh_init
                    * math.exp(-2.0 * slosh_t)
                    * math.cos(3.9 * slosh_t)
                )
                turb = 0.42 + 0.72 * self._water_energy
                w_body, meniscus = build_organic_water_paths(
                    rect=basin_rect,
                    progress=self._water_level,
                    elapsed=elapsed,
                    phases=self._card_phases,
                    slosh_tilt=slosh,
                    turbulence_boost=turb,
                    clamp_top=True,
                )
                if not w_body.isEmpty():
                    painter.save()
                    painter.setClipPath(path)
                    y_crest = basin_rect.bottom() - self._water_level * basin_rect.height()
                    w_grad = QLinearGradient(0.0, y_crest - 5.0, 0.0, rect.bottom())
                    if pal.is_dark:
                        top_a = 108 if is_hero else 72
                        bot_a = 46 if is_hero else 28
                    else:
                        top_a = 96 if is_hero else 58
                        bot_a = 40 if is_hero else 24
                    c_top = QColor(tint_c)
                    c_top.setAlpha(top_a)
                    c_bot = lerp_color(tint_c, QColor(pal.surface), 0.36)
                    c_bot.setAlpha(bot_a)
                    w_grad.setColorAt(0.0, c_top)
                    w_grad.setColorAt(1.0, c_bot)
                    painter.fillPath(w_body, w_grad)

                    if not meniscus.isEmpty():
                        crest_c = (
                            lerp_color(tint_c, QColor("#FFFFFF"), 0.32)
                            if pal.is_dark
                            else lerp_color(tint_c, QColor("#2B6906"), 0.28)
                        )
                        crest_c.setAlpha(210 if is_hero else 170)
                        painter.setPen(QPen(crest_c, 1.55))
                        painter.drawPath(meniscus)
                    painter.restore()

            # 3. Card rim border synced to water level
            fill_ratio = min(1.0, self._water_level * 1.18)
            rim_target = (
                QColor(pal.hero_border)
                if is_hero
                else lerp_color(QColor(pal.line_strong), tint_c, 0.45)
            )
            rim_c = lerp_color(QColor(pal.line), rim_target, fill_ratio)
            painter.setPen(QPen(rim_c, 1.5 if (is_hero and fill_ratio > 0.3) else 1.0))
            painter.drawPath(path)

            # 4. Crisp unobstructed Bento typography in upper dry zone
            badge_w = 0.0
            if self._badge:
                painter.setFont(self._f_badge)
                tw = painter.fontMetrics().horizontalAdvance(self._badge)
                badge_w = tw + 14.0
                b_rect = QRectF(right - badge_w, rect.top() + 9.5, badge_w, 18.0)
                b_path = QPainterPath()
                b_path.addRoundedRect(b_rect, 9.0, 9.0)
                painter.fillPath(b_path, QColor(pal.accent))
                painter.setPen(QColor(pal.accent_ink))
                painter.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, self._badge)

            dot_p = QPainterPath()
            dot_p.addEllipse(QRectF(left, rect.top() + 15.0, 7.0, 7.0))
            painter.fillPath(dot_p, QColor(self._algo.color))

            painter.setFont(self._f_title)
            painter.setPen(QColor(pal.text_soft if self._has_result else pal.muted))
            name_w = width - 13.0 - (badge_w + 6.0 if badge_w else 0.0)
            title_txt = self._algo.short if width < 175 else self._algo.label
            painter.drawText(
                QRectF(left + 13.0, rect.top() + 9.0, max(10.0, name_w), 19.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                painter.fontMetrics().elidedText(
                    title_txt, Qt.TextElideMode.ElideRight, max(10, int(name_w))
                ),
            )

            if self._headline_small:
                painter.setFont(self._f_val_sm)
                painter.setPen(QColor(pal.text))
            else:
                painter.setFont(self._f_val_lg)
                painter.setPen(
                    QColor(
                        pal.accent_text
                        if (self._winner or self._selected)
                        else pal.text
                    )
                )
            painter.drawText(
                QRectF(left, rect.top() + 30.0, width, 28.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                painter.fontMetrics().elidedText(
                    self._headline, Qt.TextElideMode.ElideRight, int(width)
                ),
            )

            sub_line = self._meta
            if self._detail and not has_two_sublines:
                sub_line = (
                    f"{self._meta} · {self._detail}" if self._meta else self._detail
                )
            painter.setFont(self._f_meta)
            painter.setPen(QColor(pal.text_soft if self._has_result else pal.muted))
            painter.drawText(
                QRectF(left, rect.top() + 60.5, width, 17.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                painter.fontMetrics().elidedText(
                    sub_line, Qt.TextElideMode.ElideRight, int(width)
                ),
            )
            if has_two_sublines:
                painter.setFont(self._f_detail)
                painter.setPen(QColor(pal.muted))
                painter.drawText(
                    QRectF(left, rect.top() + 78.0, width, 16.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    painter.fontMetrics().elidedText(
                        self._detail, Qt.TextElideMode.ElideRight, int(width)
                    ),
                )
            painter.end()
            return

        if is_hero:
            hero_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
            hero_grad.setColorAt(0.0, QColor(pal.hero_grad_top))
            hero_grad.setColorAt(1.0, QColor(pal.hero_grad_bottom))
            painter.fillPath(path, hero_grad)
            painter.setPen(QPen(QColor(pal.hero_border), 1.6))
        else:
            base = QColor(pal.surface)
            hover_mix = self._hover * (0.85 if pal.is_dark else 0.42)
            painter.fillPath(
                path, lerp_color(base, QColor(pal.surface_raised), hover_mix)
            )
            painter.setPen(
                QPen(
                    lerp_color(QColor(pal.line), QColor(pal.line_strong), self._hover),
                    1.0,
                )
            )
        painter.drawPath(path)

        left = 15.0 + 34.0 + 13.0
        right = rect.right() - 14.0
        width = max(10.0, right - left)

        badge_w = 0.0
        if self._badge:
            badge_font = make_ui_font(10, QFont.Weight.Bold)
            painter.setFont(badge_font)
            text_w = painter.fontMetrics().horizontalAdvance(self._badge)
            badge_w = text_w + 15.0
            badge_rect = QRectF(right - badge_w, 13.0 + lift_y, badge_w, 18.0)
            badge_path = QPainterPath()
            badge_path.addRoundedRect(badge_rect, 9.0, 9.0)
            painter.fillPath(badge_path, QColor(pal.accent))
            painter.setPen(QColor(pal.accent_ink))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, self._badge)

        name_font = make_ui_font(12, QFont.Weight.DemiBold)
        painter.setFont(name_font)
        painter.setPen(QColor(pal.text_soft if self._has_result else pal.muted))
        name_w = width - (badge_w + 8.0 if badge_w else 0.0)
        painter.drawText(
            QRectF(left, 13.0 + lift_y, name_w, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                self._algo.label, Qt.TextElideMode.ElideRight, int(name_w)
            ),
        )

        if self._headline_small:
            painter.setFont(make_ui_font(15, QFont.Weight.DemiBold))
            painter.setPen(QColor(pal.text))
        else:
            painter.setFont(make_ui_font(22, QFont.Weight.Bold))
            painter.setPen(
                QColor(
                    pal.accent_text if (self._winner or self._selected) else pal.text
                )
            )
        painter.drawText(
            QRectF(left, 34.0 + lift_y, width, 30.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                self._headline, Qt.TextElideMode.ElideRight, int(width)
            ),
        )

        painter.setFont(make_ui_font(11.5, QFont.Weight.Medium))
        painter.setPen(QColor(pal.muted))
        painter.drawText(
            QRectF(left, 66.0 + lift_y, width, 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                self._meta, Qt.TextElideMode.ElideRight, int(width)
            ),
        )
        if self._detail:
            painter.setPen(QColor(pal.faint if not self._has_result else pal.muted))
            painter.drawText(
                QRectF(left, 83.0 + lift_y, width, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                painter.fontMetrics().elidedText(
                    self._detail, Qt.TextElideMode.ElideRight, int(width)
                ),
            )

        if self._kb_focus and self.hasFocus():
            ring = QColor(pal.hero_border)
            ring.setAlpha(170)
            painter.setPen(QPen(ring, 1.2))
            painter.drawRoundedRect(
                rect.adjusted(3.0, 3.0, -3.0, -3.0),
                T.RADIUS_CARD - 3.0,
                T.RADIUS_CARD - 3.0,
            )
        painter.end()

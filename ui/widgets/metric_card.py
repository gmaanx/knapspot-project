from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QRectF, QVariantAnimation, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui import theme as T
from ui.animations import (
    ShimmerSkeleton,
    animate_counter,
    make_ui_font,
    prefers_reduced_motion,
)
from ui.widgets.elided_label import ElidedLabel


class MetricCard(QWidget):
    def __init__(
        self,
        title: str,
        initial_value: str = "—",
        subtitle: str = "",
        accent: bool = False,
        capacity_gauge: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._numeric_value = 0.0
        self._accent = accent
        self._has_gauge = capacity_gauge
        self._fill = 0.0

        self._fill_animation = QVariantAnimation(self)
        self._fill_animation.setDuration(480)
        self._fill_animation.setEasingCurve(T.ease_out())
        self._fill_animation.valueChanged.connect(self._paint_fill)

        self.setFixedHeight(84)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 11)
        layout.setSpacing(2)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self._title_label = ElidedLabel(title.upper(), self)
        self._title_label.setFont(make_ui_font(10, QFont.Weight.Bold))
        top_row.addWidget(self._title_label, 1)

        self._badge_label = QLabel(self)
        self._badge_label.setVisible(False)
        top_row.addWidget(self._badge_label)
        layout.addLayout(top_row)

        self._content = QStackedWidget(self)
        self._result = QWidget(self._content)
        result_layout = QVBoxLayout(self._result)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(1)

        self._value_label = ElidedLabel(initial_value, self._result)
        self._value_label.setFont(make_ui_font(21, QFont.Weight.Bold))
        self._value_label.setFixedHeight(27)
        result_layout.addWidget(self._value_label)

        self._subtitle_label = ElidedLabel(subtitle, self._result)
        self._subtitle_label.setFont(make_ui_font(11, QFont.Weight.Medium))
        result_layout.addWidget(self._subtitle_label)

        self._skeleton = ShimmerSkeleton(
            bar_heights=(19, 8),
            bar_widths=(0.58, 0.78),
            parent=self._content,
        )
        self._content.addWidget(self._result)
        self._content.addWidget(self._skeleton)
        layout.addWidget(self._content)

        self.refresh_theme()

    def refresh_theme(self) -> None:
        pal = T.palette_for(self)
        r, g, b = pal.accent_rgb
        self._title_label.setStyleSheet(f"color: {pal.faint}; letter-spacing: 0.4px;")
        self._subtitle_label.setStyleSheet(f"color: {pal.muted};")
        self._badge_label.setStyleSheet(
            f"background: rgba({r}, {g}, {b}, 0.14); color: {pal.accent_text};"
            f"border: 1px solid rgba({r}, {g}, {b}, 0.36); border-radius: 8px;"
            "padding: 1px 7px; font-size: 10px; font-weight: 700;"
        )
        self._sync_colors()
        self.update()

    def _sync_colors(self) -> None:
        pal = T.palette_for(self)
        self._value_label.setStyleSheet(
            f"color: {pal.accent_text if self._accent else pal.text};"
        )

    def set_accent(self, accent: bool) -> None:
        if self._accent != accent:
            self._accent = accent
            self._sync_colors()
            self.update()

    def set_title(self, title: str) -> None:
        self._title_label.setText(title.upper())

    def set_fill(self, ratio: float) -> None:
        self._has_gauge = True
        target = max(0.0, min(1.0, ratio))
        self._fill_animation.stop()
        if not self.isVisible() or prefers_reduced_motion():
            self._paint_fill(target)
            return
        self._fill_animation.setStartValue(self._fill)
        self._fill_animation.setEndValue(target)
        self._fill_animation.start()

    def clear_fill(self) -> None:
        self._has_gauge = False
        self._fill = 0.0
        self.update()

    @Slot(object)
    def _paint_fill(self, value: object) -> None:
        self._fill = float(value)
        self.update()

    def set_loading(self, loading: bool) -> None:
        if loading:
            self._badge_label.setVisible(False)
            self._content.setCurrentWidget(self._skeleton)
            self._skeleton.start()
        else:
            self._content.setCurrentWidget(self._result)
            self._skeleton.stop()

    def set_badge(self, text: str = "") -> None:
        if text:
            self._badge_label.setText(text)
            self._badge_label.setVisible(True)
        else:
            self._badge_label.setVisible(False)

    def set_text_value(self, text: str, subtitle: str | None = None) -> None:
        self.set_loading(False)
        animation = getattr(self._value_label, "_active_counter_anim", None)
        if animation is not None:
            animation.stop()
        self._value_label.setText(text)
        self._sync_colors()
        if subtitle is not None:
            self._subtitle_label.setText(subtitle)

    def set_animated_value(
        self,
        target: float,
        formatter: Callable[[float], str],
        subtitle: str | None = None,
        duration: int = 680,
    ) -> None:
        self.set_loading(False)
        start = self._numeric_value
        self._numeric_value = float(target)
        animate_counter(
            label=self._value_label,
            start_value=start,
            end_value=target,
            formatter=formatter,
            duration=duration,
            parent=self,
        )
        if subtitle is not None:
            self._subtitle_label.setText(subtitle)

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        r, g, b = pal.accent_rgb
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())

        if self._accent:
            tint = QPainterPath()
            tint.addRoundedRect(rect.adjusted(2.0, 2.0, -2.0, -2.0), 11.0, 11.0)
            painter.fillPath(tint, QColor(r, g, b, 13))

            top_bar = QPainterPath()
            top_bar.addRoundedRect(
                QRectF(16.0, 0.0, 38.0, 2.5), 1.25, 1.25
            )
            painter.fillPath(top_bar, QColor(pal.accent))

        if self._has_gauge:
            bar_rect = QRectF(16.0, rect.bottom() - 5.5, rect.width() - 32.0, 2.5)
            track_p = QPainterPath()
            track_p.addRoundedRect(bar_rect, 1.25, 1.25)
            painter.fillPath(track_p, QColor(pal.line))
            if self._fill > 0.005:
                fill_w = max(4.0, bar_rect.width() * self._fill)
                fill_r = QRectF(
                    bar_rect.left(), bar_rect.top(), fill_w, bar_rect.height()
                )
                fill_p = QPainterPath()
                fill_p.addRoundedRect(fill_r, 1.25, 1.25)
                painter.fillPath(fill_p, QColor(pal.accent))

        painter.end()

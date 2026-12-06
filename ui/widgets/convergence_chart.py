from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Slot
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.knapsack import KnapsackProblem
from ui import theme as T
from ui.animations import (
    HIGH_FPS_CLOCK,
    SmoothTween,
    lerp_color,
    make_ui_font,
    prefers_reduced_motion,
)
from ui.widgets.elided_label import ElidedLabel


@dataclass(frozen=True)
class _SeriesStyle:
    key: str
    short_label: str
    color: str
    pen_style: Qt.PenStyle
    width: float


SERIES_STYLES: dict[str, _SeriesStyle] = {
    "Simulated Annealing": _SeriesStyle(
        key="Simulated Annealing",
        short_label="SA",
        color=T.VIOLET,
        pen_style=Qt.PenStyle.SolidLine,
        width=2.5,
    ),
    "Local Beam Search": _SeriesStyle(
        key="Local Beam Search",
        short_label="Beam",
        color=T.AMBER,
        pen_style=Qt.PenStyle.DashLine,
        width=2.3,
    ),
    "Binary Firefly Algorithm": _SeriesStyle(
        key="Binary Firefly Algorithm",
        short_label="Firefly",
        color=T.AQUA,
        pen_style=Qt.PenStyle.DashDotLine,
        width=2.3,
    ),
}


class _SeriesLegendToggle(QPushButton):
    def __init__(self, style: _SeriesStyle, parent: QWidget) -> None:
        super().__init__(style.short_label, parent)
        self._style = style
        self._hovered = False
        self.setCheckable(True)
        self.setChecked(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(make_ui_font(11, QFont.Weight.DemiBold))

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + 26, 26)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 7.5, 7.5)

        checked = self.isChecked()
        bg = (
            QColor(pal.surface_raised)
            if checked
            else (QColor(pal.surface) if self._hovered else QColor(pal.sunken))
        )
        border = (
            QColor(pal.line_strong)
            if (checked or self._hovered)
            else QColor(pal.line)
        )
        painter.fillPath(path, bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(path)

        dot_c = QColor(self._style.color) if checked else QColor(pal.faint)
        dot_path = QPainterPath()
        dot_path.addEllipse(QRectF(9.0, self.height() / 2.0 - 3.2, 6.4, 6.4))
        painter.fillPath(dot_path, dot_c)

        painter.setFont(self.font())
        painter.setPen(QColor(pal.text if checked else pal.muted))
        text_rect = rect.adjusted(19.0, 0.0, -7.0, 0.0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class _ChartActionChip(QPushButton):
    def __init__(self, text: str, parent: QWidget) -> None:
        super().__init__(text, parent)
        self._hovered = False
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(make_ui_font(11, QFont.Weight.DemiBold))

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + 15, 26)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 7.5, 7.5)
        painter.fillPath(
            path, QColor(pal.surface_raised if self._hovered else pal.surface)
        )
        painter.setPen(
            QPen(QColor(pal.line_strong if self._hovered else pal.line), 1.0)
        )
        painter.drawPath(path)
        painter.setFont(self.font())
        painter.setPen(QColor(pal.text if self._hovered else pal.text_soft))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class _DarkTooltipCard(QFrame):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(3)

        self._header_lbl = QLabel("", self)
        self._header_lbl.setFont(make_ui_font(10, QFont.Weight.Bold))
        layout.addWidget(self._header_lbl)

        self._body_lbl = QLabel("", self)
        self._body_lbl.setFont(make_ui_font(11, QFont.Weight.DemiBold))
        self._body_lbl.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self._body_lbl)
        self.refresh_theme()
        self.setVisible(False)

    def refresh_theme(self) -> None:
        pal = T.palette_for(self)
        bg = QColor(pal.surface_raised if pal.is_dark else pal.surface)
        border = "rgba(255, 255, 255, 42)" if pal.is_dark else "rgba(24, 42, 28, 38)"
        self.setStyleSheet(
            f"QFrame {{ background-color: rgba({bg.red()}, {bg.green()}, {bg.blue()}, 192);"
            f"border: 1px solid {border}; border-radius: 10px; }}"
            f"QLabel {{ border: none; background: transparent; color: {pal.text}; }}"
        )
        self._header_lbl.setStyleSheet(f"color: {pal.muted};")

    def update_content(self, header: str, html_lines: list[str]) -> None:
        self._header_lbl.setText(header)
        self._body_lbl.setText("<br/>".join(html_lines))
        self.adjustSize()


class _DarkChartSkeleton(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._phase = 0.0
        self._active = False
        self.setVisible(False)

    def start(self) -> None:
        self._active = True
        self.setGeometry(self.parentWidget().rect())
        self.setVisible(True)
        self.raise_()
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
        self._phase = (self._phase + 1.2 * dt) % 1.45
        self.update()
        return True

    def paintEvent(self, event) -> None:
        pal = T.palette_for(self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        painter.fillRect(rect, QColor(pal.surface))

        w = rect.width()
        h = rect.height()
        cx = (self._phase - 0.22) * w * 1.35
        c_edge = QColor(pal.surface_raised)
        c_mid = QColor(pal.line_strong)
        grad = QLinearGradient(cx - w * 0.30, 0, cx + w * 0.30, 0)
        grad.setColorAt(0.0, c_edge)
        grad.setColorAt(0.5, c_mid)
        grad.setColorAt(1.0, c_edge)
        brush = c_edge if prefers_reduced_motion() else grad

        for row_idx in range(4):
            y = 22.0 + row_idx * ((h - 54.0) / 3.0)
            bar = QRectF(36.0, y, max(70.0, w - 54.0), 7.0)
            path = QPainterPath()
            path.addRoundedRect(bar, 3.5, 3.5)
            painter.fillPath(path, brush)
        painter.end()


class _PlotRevealOverlay(QWidget):
    """Zero-overhead 165+ FPS dual-pixmap left-to-right curve reveal."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._bg_pix: QPixmap | None = None
        self._full_pix: QPixmap | None = None
        self._x_start = 0.0
        self._x_span = 1.0
        self._frac = 1.0
        self.hide()

    def begin(
        self, bg_pix: QPixmap, full_pix: QPixmap, x_start: float, x_end: float
    ) -> None:
        self._bg_pix = bg_pix
        self._full_pix = full_pix
        self._x_start = max(0.0, x_start)
        self._x_span = max(1.0, x_end - self._x_start)
        self._frac = 0.0
        if self.parentWidget() is not None:
            self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.update()

    def set_fraction(self, frac: float) -> None:
        self._frac = max(0.0, min(1.0, float(frac)))
        self.update()

    def finish(self) -> None:
        self._bg_pix = None
        self._full_pix = None
        self.hide()

    def paintEvent(self, event) -> None:
        if self._bg_pix is None or self._full_pix is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._bg_pix)
        reveal_x = self._x_start + self._x_span * self._frac
        if reveal_x > 0.5:
            painter.setClipRect(QRectF(0.0, 0.0, reveal_x, float(self.height())))
            painter.drawPixmap(0, 0, self._full_pix)
        painter.end()


class ConvergenceChartWidget(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")

        self._raw_histories: dict[str, list[float]] = {}
        self._plotted_xy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._plot_items: dict[str, pg.PlotDataItem] = {}
        self._scatter_item: pg.ScatterPlotItem | None = None
        self._ref_line: pg.InfiniteLine | None = None
        self._last_preview_problem: KnapsackProblem | None = None
        self._series_visible: dict[str, bool] = {
            name: True for name in SERIES_STYLES
        }
        self._highlighted_algo: str | None = None
        self._normalized_x = True
        self._reveal_anim: SmoothTween | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 13, 18, 11)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self._title_label = QLabel("Đường cong hội tụ", self)
        self._title_label.setObjectName("CardTitle")
        header.addWidget(self._title_label, 1)

        self._series_buttons: list[_SeriesLegendToggle] = []
        for algo_name, style in SERIES_STYLES.items():
            btn = _SeriesLegendToggle(style, self)
            btn.toggled.connect(
                lambda checked, name=algo_name: self._on_toggle_series(
                    name, checked
                )
            )
            self._series_buttons.append(btn)
            header.addWidget(btn)

        self._axis_mode_btn = _ChartActionChip("% tiến trình", self)
        self._axis_mode_btn.clicked.connect(self._toggle_axis_mode)
        header.addWidget(self._axis_mode_btn)

        self._reset_btn = _ChartActionChip("Khớp khung", self)
        self._reset_btn.clicked.connect(self._reset_view)
        header.addWidget(self._reset_btn)

        root.addLayout(header)

        pg.setConfigOptions(antialias=True)
        self._plot_widget = pg.PlotWidget(self)
        self._plot_widget.setMinimumHeight(170)
        self._plot_widget.setMenuEnabled(False)
        self._plot_widget.showGrid(x=True, y=True, alpha=1.0)

        plot_item = self._plot_widget.getPlotItem()
        plot_item.setContentsMargins(2, 4, 8, 2)

        tick_font = make_ui_font(10, QFont.Weight.Normal)
        for axis_name in ("bottom", "left"):
            axis = plot_item.getAxis(axis_name)
            axis.setTickFont(tick_font)
            axis.setStyle(tickLength=-3, tickTextOffset=5)

        plot_item.getAxis("left").setGrid(18)
        plot_item.getAxis("bottom").setGrid(12)

        self._vline = pg.InfiniteLine(angle=90, movable=False)
        self._hline = pg.InfiniteLine(angle=0, movable=False)
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._plot_widget.addItem(self._vline, ignoreBounds=True)
        self._plot_widget.addItem(self._hline, ignoreBounds=True)

        self._tooltip_card = _DarkTooltipCard(self._plot_widget)
        self._skeleton_overlay = _DarkChartSkeleton(self._plot_widget)
        self._reveal_overlay = _PlotRevealOverlay(self._plot_widget)

        self._mouse_proxy = pg.SignalProxy(
            self._plot_widget.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_mouse_moved,
        )

        root.addWidget(self._plot_widget, 1)
        self.refresh_theme()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._skeleton_overlay.isVisible():
            self._skeleton_overlay.setGeometry(self._plot_widget.rect())

    def refresh_theme(self) -> None:
        pal = T.palette_for(self)
        self._plot_widget.setBackground(pal.surface)
        plot_item = self._plot_widget.getPlotItem()
        plot_item.getViewBox().setBackgroundColor(pal.surface)
        for axis_name in ("bottom", "left"):
            axis = plot_item.getAxis(axis_name)
            axis.setPen(pg.mkPen(pal.line, width=1))
            axis.setTextPen(pg.mkPen(pal.muted))
        self._vline.setPen(pg.mkPen(pal.line_strong, width=1.0, style=Qt.PenStyle.DashLine))
        self._hline.setPen(pg.mkPen(pal.line, width=1.0, style=Qt.PenStyle.DotLine))
        self._tooltip_card.refresh_theme()
        for btn in self._series_buttons:
            btn.update()
        self._axis_mode_btn.update()
        self._reset_btn.update()
        if not self._raw_histories and self._last_preview_problem is not None:
            self.set_problem_preview(self._last_preview_problem)
        self.update()

    def _set_convergence_controls_visible(self, visible: bool) -> None:
        for btn in self._series_buttons:
            btn.setVisible(visible)
        self._axis_mode_btn.setVisible(visible)

    def _clear_plot_series(self) -> None:
        for item in self._plot_items.values():
            self._plot_widget.removeItem(item)
        self._plot_items.clear()
        self._plotted_xy.clear()
        if self._scatter_item is not None:
            self._plot_widget.removeItem(self._scatter_item)
            self._scatter_item = None
        if self._ref_line is not None:
            self._plot_widget.removeItem(self._ref_line)
            self._ref_line = None
        self._tooltip_card.setVisible(False)
        self._vline.setVisible(False)
        self._hline.setVisible(False)

    def set_problem_preview(self, problem: KnapsackProblem) -> None:
        self._last_preview_problem = problem
        self.set_loading(False)
        if self._reveal_anim is not None:
            self._reveal_anim.stop()
            self._reveal_anim = None
        self._reveal_overlay.finish()
        self._raw_histories.clear()
        self._clear_plot_series()
        self._set_convergence_controls_visible(False)

        self._title_label.setText("Phân bố vật phẩm")

        pal = T.palette_for(self)
        plot_item = self._plot_widget.getPlotItem()
        plot_item.setLabel(
            "left", "Giá trị (v)", color=pal.muted, **{"font-size": "11px"}
        )
        plot_item.setLabel(
            "bottom", "Trọng lượng (w)", color=pal.muted, **{"font-size": "11px"}
        )

        if not problem.items:
            return

        sample = problem.items
        if len(sample) > 400:
            step = max(1, len(sample) // 400)
            sample = sample[::step]

        ws = np.asarray([it.weight for it in sample], dtype=float)
        vs = np.asarray([it.value for it in sample], dtype=float)
        ratios = vs / np.maximum(1.0, ws)
        r_min, r_max = float(np.min(ratios)), float(np.max(ratios))
        r_span = max(1e-6, r_max - r_min)

        low_c = QColor(pal.line_strong)
        high_c = QColor(pal.accent)
        brushes = [
            pg.mkBrush(lerp_color(low_c, high_c, float((r - r_min) / r_span)))
            for r in ratios
        ]
        scatter = pg.ScatterPlotItem(
            x=ws,
            y=vs,
            size=7.0,
            pen=pg.mkPen(None),
            brush=brushes,
        )
        self._scatter_item = scatter
        self._plot_widget.addItem(scatter)

        mean_w = float(np.mean(ws))
        self._ref_line = pg.InfiniteLine(
            pos=mean_w,
            angle=90,
            movable=False,
            pen=pg.mkPen(pal.line_strong, width=1.1, style=Qt.PenStyle.DashLine),
        )
        self._plot_widget.addItem(self._ref_line)

        w_max = max(10.0, float(np.max(ws)))
        v_max = max(10.0, float(np.max(vs)))
        self._plot_widget.setXRange(0.0, w_max * 1.06, padding=0.0)
        self._plot_widget.setYRange(0.0, v_max * 1.12, padding=0.0)

    def set_loading(self, loading: bool) -> None:
        if loading:
            if self._reveal_anim is not None:
                self._reveal_anim.stop()
            self._reveal_overlay.finish()
            self._tooltip_card.setVisible(False)
            self._vline.setVisible(False)
            self._hline.setVisible(False)
            self._skeleton_overlay.start()
        else:
            self._skeleton_overlay.stop()

    def set_highlighted_algorithm(self, algo_name: str | None) -> None:
        """Emphasize a single algorithm's convergence curve on card/table hover or click."""
        if self._highlighted_algo == algo_name:
            return
        self._highlighted_algo = algo_name
        if not self._plot_items:
            return
        if self._reveal_anim is not None:
            self._reveal_anim.stop()
            self._reveal_anim = None
        self._reveal_overlay.finish()
        for name, curve in self._plot_items.items():
            style = SERIES_STYLES.get(name)
            if style is None:
                continue
            if algo_name is None:
                curve.setPen(
                    pg.mkPen(color=style.color, width=style.width, style=style.pen_style)
                )
                curve.setZValue(1)
            elif name == algo_name:
                curve.setPen(
                    pg.mkPen(color=style.color, width=style.width + 1.15, style=Qt.PenStyle.SolidLine)
                )
                curve.setZValue(10)
            else:
                dim = QColor(style.color)
                dim.setAlpha(68)
                curve.setPen(
                    pg.mkPen(color=dim, width=max(1.4, style.width - 0.7), style=style.pen_style)
                )
                curve.setZValue(0)

    def set_histories(
        self,
        histories: dict[str, list[float]],
        subtitle: str = "",
        animate_reveal: bool = True,
    ) -> None:
        self.set_loading(False)
        self._raw_histories = {
            name: list(values)
            for name, values in histories.items()
            if values
        }
        self._title_label.setText("Đường cong hội tụ")
        self._set_convergence_controls_visible(True)
        self._render_curves(animate_reveal=animate_reveal)

    def _render_curves(self, animate_reveal: bool = True) -> None:
        if self._reveal_anim is not None:
            self._reveal_anim.stop()
            self._reveal_anim = None
        self._reveal_overlay.finish()

        self._clear_plot_series()
        if not self._raw_histories:
            return

        pal = T.palette_for(self)
        plot_item = self._plot_widget.getPlotItem()
        plot_item.setLabel(
            "left", "Giá trị mục tiêu", color=pal.muted, **{"font-size": "11px"}
        )
        plot_item.setLabel(
            "bottom",
            "Tiến trình hội tụ (%)" if self._normalized_x else "Thế hệ / Vòng lặp",
            color=pal.muted,
            **{"font-size": "11px"},
        )

        all_x_max = 1.0
        all_y_min = float("inf")
        all_y_max = float("-inf")

        for algo_name, values in self._raw_histories.items():
            style = SERIES_STYLES.get(algo_name)
            if style is None or not values:
                continue

            y_arr = np.asarray(values, dtype=float)
            count = len(y_arr)
            if self._normalized_x:
                x_arr = (
                    np.linspace(0.0, 100.0, count)
                    if count > 1
                    else np.asarray([100.0])
                )
            else:
                x_arr = np.arange(1, count + 1, dtype=float)

            all_x_max = max(all_x_max, float(x_arr[-1]))
            all_y_min = min(all_y_min, float(np.min(y_arr)))
            all_y_max = max(all_y_max, float(np.max(y_arr)))

            pen = pg.mkPen(
                color=style.color,
                width=style.width,
                style=style.pen_style,
            )
            curve = self._plot_widget.plot(
                [], [], pen=pen, name=algo_name, skipFiniteCheck=True
            )
            curve.setVisible(self._series_visible.get(algo_name, True))
            self._plot_items[algo_name] = curve
            self._plotted_xy[algo_name] = (x_arr, y_arr)

        self._plot_widget.enableAutoRange(enable=False)
        y_span = max(1.0, all_y_max - all_y_min)
        x_min = 0.0 if self._normalized_x else 1.0
        self._plot_widget.setXRange(x_min, all_x_max, padding=0.02)
        self._plot_widget.setYRange(
            all_y_min - y_span * 0.08,
            all_y_max + y_span * 0.09,
            padding=0.0,
        )

        can_fast_reveal = (
            animate_reveal
            and not prefers_reduced_motion()
            and self.isVisible()
            and self._plot_widget.width() > 20
        )
        bg_pix = self._plot_widget.grab() if can_fast_reveal else None

        for algo_name, (x_arr, y_arr) in self._plotted_xy.items():
            curve = self._plot_items.get(algo_name)
            if curve is not None:
                curve.setData(x_arr, y_arr, skipFiniteCheck=True)

        self._reveal_overlay.finish()
        if not can_fast_reveal or bg_pix is None:
            return

        full_pix = self._plot_widget.grab()
        vb_rect = self._plot_widget.getPlotItem().vb.sceneBoundingRect()
        self._reveal_overlay.begin(
            bg_pix, full_pix, float(vb_rect.left()), float(vb_rect.right())
        )

        anim = SmoothTween(self)
        anim.setDuration(760)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(T.ease_out())
        anim.valueChanged.connect(self._on_reveal_step)
        anim.finished.connect(self._reveal_overlay.finish)
        self._reveal_anim = anim
        anim.start()

    @Slot(object)
    def _on_reveal_step(self, val: object) -> None:
        self._reveal_overlay.set_fraction(float(val))

    @Slot()
    def _toggle_axis_mode(self) -> None:
        self._normalized_x = not self._normalized_x
        self._axis_mode_btn.setText(
            "% tiến trình" if self._normalized_x else "Vòng lặp"
        )
        self._axis_mode_btn.updateGeometry()
        if self._raw_histories:
            self._render_curves(animate_reveal=True)

    def _on_toggle_series(self, algo_name: str, visible: bool) -> None:
        self._series_visible[algo_name] = visible
        curve = self._plot_items.get(algo_name)
        if curve is not None:
            curve.setVisible(visible)

    @Slot()
    def _reset_view(self) -> None:
        if self._raw_histories:
            self._render_curves(animate_reveal=False)
        else:
            self._plot_widget.autoRange(padding=0.05)

    def leaveEvent(self, event) -> None:
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._tooltip_card.setVisible(False)
        super().leaveEvent(event)

    def _on_mouse_moved(self, evt: tuple) -> None:
        if not self._plotted_xy or self._skeleton_overlay.isVisible():
            return
        scene_pos = evt[0]
        vb = self._plot_widget.getPlotItem().vb
        if not self._plot_widget.sceneBoundingRect().contains(scene_pos):
            self._vline.setVisible(False)
            self._hline.setVisible(False)
            self._tooltip_card.setVisible(False)
            return

        mouse_point = vb.mapSceneToView(scene_pos)
        x_val = float(mouse_point.x())
        y_val = float(mouse_point.y())

        self._vline.setPos(x_val)
        self._hline.setPos(y_val)
        self._vline.setVisible(True)
        self._hline.setVisible(True)

        header_text = (
            f"Tiến trình {max(0.0, min(100.0, x_val)):.1f}%"
            if self._normalized_x
            else f"Vòng lặp {max(1, int(round(x_val)))}"
        )
        html_rows: list[str] = []

        pal = T.palette_for(self)
        for algo_name, style in SERIES_STYLES.items():
            if not self._series_visible.get(algo_name, True):
                continue
            xy = self._plotted_xy.get(algo_name)
            if xy is None:
                continue
            x_arr, y_arr = xy
            idx = int(np.searchsorted(x_arr, x_val))
            idx = max(0, min(len(y_arr) - 1, idx))
            val_str = f"{y_arr[idx]:,.2f}"
            html_rows.append(
                f'<span style="color:{style.color};">●</span> '
                f'<span style="color:{pal.text_soft};">{style.short_label}:</span> '
                f'<b style="color:{pal.text};">{val_str}</b>'
            )

        if html_rows:
            self._tooltip_card.update_content(header_text, html_rows)
            view_pos = self._plot_widget.mapFromScene(scene_pos)
            tx = view_pos.x() + 14
            ty = view_pos.y() - self._tooltip_card.height() // 2
            max_x = self._plot_widget.width() - self._tooltip_card.width() - 8
            max_y = self._plot_widget.height() - self._tooltip_card.height() - 8
            if tx > max_x:
                tx = max(8, view_pos.x() - self._tooltip_card.width() - 14)
            ty = max(8, min(max_y, ty))
            self._tooltip_card.move(QPoint(tx, ty))
            self._tooltip_card.setVisible(True)
            self._tooltip_card.raise_()

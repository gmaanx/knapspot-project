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

from core.exact_oracle import ExactOracleResult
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
    "SA + Local Beam": _SeriesStyle(
        key="SA + Local Beam",
        short_label="SA + Beam",
        color=T.HYBRID_LIME,
        pen_style=Qt.PenStyle.SolidLine,
        width=2.8,
    ),
    "Binary Firefly Algorithm": _SeriesStyle(
        key="Binary Firefly Algorithm",
        short_label="Firefly",
        color=T.TEAL_FIREFLY,
        pen_style=Qt.PenStyle.DashDotLine,
        width=2.4,
    ),
    "Simulated Annealing": _SeriesStyle(
        key="Simulated Annealing",
        short_label="SA",
        color=T.EMERALD_SA,
        pen_style=Qt.PenStyle.DotLine,
        width=2.1,
    ),
    "Local Beam Search": _SeriesStyle(
        key="Local Beam Search",
        short_label="Beam",
        color=T.GOLD_BEAM,
        pen_style=Qt.PenStyle.DashLine,
        width=2.2,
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
    def __init__(
        self, text: str, parent: QWidget, checkable: bool = False
    ) -> None:
        super().__init__(text, parent)
        self._hovered = False
        self.setCheckable(checkable)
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
        active = self.isCheckable() and self.isChecked()
        if active:
            bg = QColor(pal.accent)
            bg.setAlpha(44 if pal.is_dark else 58)
            painter.fillPath(path, bg)
            painter.setPen(QPen(QColor(pal.accent), 1.15))
            painter.drawPath(path)
            painter.setFont(self.font())
            painter.setPen(QColor(pal.accent_text if not pal.is_dark else pal.accent))
        else:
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
    _AXIS_MODES: tuple[tuple[str, str, str], ...] = (
        ("norm", "% tiến trình", "Tiến trình hội tụ (%)"),
        ("nfe", "Trục NFE", "Số lần đánh giá hàm mục tiêu (NFE)"),
        ("time", "Trục ms", "Thời gian thực thi tích lũy (ms)"),
        ("iter", "Vòng lặp", "Thế hệ / Vòng lặp"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")

        self._raw_histories: dict[str, list[float]] = {}
        self._nfe_axes: dict[str, list[float]] = {}
        self._time_axes_ms: dict[str, list[float]] = {}
        self._diversity_histories: dict[str, list[float]] = {}
        self._reheat_steps: dict[str, list[int]] = {}
        self._oracle: ExactOracleResult | None = None

        self._plotted_xy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._plot_items: dict[str, pg.PlotDataItem] = {}
        self._scatter_item: pg.ScatterPlotItem | None = None
        self._reheat_marker_item: pg.ScatterPlotItem | None = None
        self._ref_line: pg.InfiniteLine | None = None
        self._oracle_label_item: pg.TextItem | None = None
        self._last_preview_problem: KnapsackProblem | None = None
        self._series_visible: dict[str, bool] = {
            name: True for name in SERIES_STYLES
        }
        self._highlighted_algo: str | None = None
        self._axis_mode_idx = 0
        self._xray_mode = False
        self._reveal_anim: SmoothTween | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 11)
        root.setSpacing(5)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self._title_label = ElidedLabel("Đường cong hội tụ", self)
        self._title_label.setObjectName("CardTitle")
        header.addWidget(self._title_label, 1)

        self._axis_mode_btn = _ChartActionChip("% tiến trình", self)
        self._axis_mode_btn.setToolTip(
            "Đổi trục hoành: % tiến trình · Số đánh giá NFE · Thời gian ms · Vòng lặp"
        )
        self._axis_mode_btn.clicked.connect(self._toggle_axis_mode)
        header.addWidget(self._axis_mode_btn)

        self._xray_btn = _ChartActionChip("X-Ray", self, checkable=True)
        self._xray_btn.setToolTip(
            "Soi X-Ray độ phân tán Hamming của quần thể/chùm tia & các điểm nổ Reheating"
        )
        self._xray_btn.toggled.connect(self._on_xray_toggled)
        header.addWidget(self._xray_btn)

        self._reset_btn = _ChartActionChip("Khớp khung", self)
        self._reset_btn.clicked.connect(self._reset_view)
        header.addWidget(self._reset_btn)

        root.addLayout(header)

        self._legend_bar = QWidget(self)
        legend_row = QHBoxLayout(self._legend_bar)
        legend_row.setContentsMargins(0, 0, 0, 0)
        legend_row.setSpacing(5)

        self._series_buttons: list[_SeriesLegendToggle] = []
        for algo_name, style in SERIES_STYLES.items():
            btn = _SeriesLegendToggle(style, self._legend_bar)
            btn.toggled.connect(
                lambda checked, name=algo_name: self._on_toggle_series(
                    name, checked
                )
            )
            self._series_buttons.append(btn)
            legend_row.addWidget(btn)

        legend_row.addStretch(1)
        self._oracle_badge = ElidedLabel("", self._legend_bar)
        self._oracle_badge.setFont(make_ui_font(10.5, QFont.Weight.Bold))
        legend_row.addWidget(self._oracle_badge)
        self._legend_bar.setVisible(False)
        root.addWidget(self._legend_bar)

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
        self._xray_btn.update()
        self._reset_btn.update()
        if not self._raw_histories and self._last_preview_problem is not None:
            self.set_problem_preview(self._last_preview_problem)
        self.update()

    def _set_convergence_controls_visible(self, visible: bool) -> None:
        for btn in self._series_buttons:
            btn.setVisible(visible and (btn._style.key in self._raw_histories))
        self._legend_bar.setVisible(visible)
        self._axis_mode_btn.setVisible(visible)
        self._xray_btn.setVisible(visible and bool(self._diversity_histories))

    def _clear_plot_series(self) -> None:
        for item in self._plot_items.values():
            self._plot_widget.removeItem(item)
        self._plot_items.clear()
        self._plotted_xy.clear()
        if self._scatter_item is not None:
            self._plot_widget.removeItem(self._scatter_item)
            self._scatter_item = None
        if self._reheat_marker_item is not None:
            self._plot_widget.removeItem(self._reheat_marker_item)
            self._reheat_marker_item = None
        if self._ref_line is not None:
            self._plot_widget.removeItem(self._ref_line)
            self._ref_line = None
        if self._oracle_label_item is not None:
            self._plot_widget.removeItem(self._oracle_label_item)
            self._oracle_label_item = None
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
        self._nfe_axes.clear()
        self._time_axes_ms.clear()
        self._diversity_histories.clear()
        self._reheat_steps.clear()
        self._oracle = None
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
        nfe_axes: dict[str, list[float]] | None = None,
        time_axes_ms: dict[str, list[float]] | None = None,
        diversities: dict[str, list[float]] | None = None,
        reheat_steps: dict[str, list[int]] | None = None,
        oracle: ExactOracleResult | None = None,
    ) -> None:
        self.set_loading(False)
        self._raw_histories = {
            name: list(values)
            for name, values in histories.items()
            if values
        }
        self._nfe_axes = {
            name: list(vals)
            for name, vals in (nfe_axes or {}).items()
            if vals
        }
        self._time_axes_ms = {
            name: list(vals)
            for name, vals in (time_axes_ms or {}).items()
            if vals
        }
        self._diversity_histories = {
            name: [float(v) * 100.0 for v in vals]
            for name, vals in (diversities or {}).items()
            if vals
        }
        self._reheat_steps = {
            name: list(steps)
            for name, steps in (reheat_steps or {}).items()
            if steps
        }
        self._oracle = oracle
        if self._xray_mode and not self._diversity_histories:
            self._xray_mode = False
            self._xray_btn.blockSignals(True)
            self._xray_btn.setChecked(False)
            self._xray_btn.blockSignals(False)

        self._sync_chart_title()
        if self._oracle is not None and self._oracle.reference_value > 0.0:
            ref_tag = "Exact OPT" if self._oracle.is_exact else "Cận LP"
            ref_color = "#F59E0B" if self._oracle.is_exact else "#38BDF8"
            self._oracle_badge.setText(
                f"◆ {ref_tag}: {self._oracle.reference_value:,.1f}"
            )
            self._oracle_badge.setStyleSheet(f"color: {ref_color};")
            self._oracle_badge.setVisible(True)
        else:
            self._oracle_badge.setText("")
            self._oracle_badge.setVisible(False)
        self._set_convergence_controls_visible(True)
        self._render_curves(animate_reveal=animate_reveal)

    def _sync_chart_title(self) -> None:
        if self._xray_mode:
            self._title_label.setText("X-Ray Độ phân tán Hamming")
        else:
            self._title_label.setText("Đường cong hội tụ")

    def _build_x_axis_for_algo(self, algo_name: str, count: int) -> np.ndarray:
        mode_key = self._AXIS_MODES[self._axis_mode_idx][0]
        if mode_key == "norm":
            return (
                np.linspace(0.0, 100.0, count)
                if count > 1
                else np.asarray([100.0])
            )
        if mode_key == "nfe":
            raw_nfe = self._nfe_axes.get(algo_name)
            if raw_nfe and len(raw_nfe) == count:
                return np.asarray(raw_nfe, dtype=float)
            if raw_nfe and len(raw_nfe) > 1:
                return np.interp(
                    np.linspace(0.0, 1.0, count),
                    np.linspace(0.0, 1.0, len(raw_nfe)),
                    np.asarray(raw_nfe, dtype=float),
                )
        if mode_key == "time":
            raw_t = self._time_axes_ms.get(algo_name)
            if raw_t and len(raw_t) == count:
                return np.asarray(raw_t, dtype=float)
            if raw_t and len(raw_t) > 1:
                return np.interp(
                    np.linspace(0.0, 1.0, count),
                    np.linspace(0.0, 1.0, len(raw_t)),
                    np.asarray(raw_t, dtype=float),
                )
        return np.arange(1, count + 1, dtype=float)

    def _render_curves(self, animate_reveal: bool = True) -> None:
        if self._reveal_anim is not None:
            self._reveal_anim.stop()
            self._reveal_anim = None
        self._reveal_overlay.finish()

        self._clear_plot_series()
        active_source = (
            self._diversity_histories if self._xray_mode else self._raw_histories
        )
        if not active_source:
            return

        pal = T.palette_for(self)
        plot_item = self._plot_widget.getPlotItem()
        mode_key, _, x_axis_label = self._AXIS_MODES[self._axis_mode_idx]
        plot_item.setLabel(
            "left",
            "Độ phân tán Hamming (%)" if self._xray_mode else "Giá trị mục tiêu",
            color=pal.muted,
            **{"font-size": "11px"},
        )
        plot_item.setLabel(
            "bottom",
            x_axis_label,
            color=pal.muted,
            **{"font-size": "11px"},
        )

        all_x_min = float("inf")
        all_x_max = 1.0
        all_y_min = float("inf")
        all_y_max = float("-inf")

        for algo_name, values in active_source.items():
            style = SERIES_STYLES.get(algo_name)
            if style is None or not values:
                continue

            y_arr = np.asarray(values, dtype=float)
            count = len(y_arr)
            x_arr = self._build_x_axis_for_algo(algo_name, count)

            all_x_min = min(all_x_min, float(x_arr[0]))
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

        # Vẽ đường trần Exact OPT / Dantzig LP Relaxation khi đang soi hội tụ mục tiêu
        if (
            not self._xray_mode
            and self._oracle is not None
            and self._oracle.reference_value > 0.0
            and np.isfinite(all_y_max)
        ):
            ref_y = float(self._oracle.reference_value)
            all_y_max = max(all_y_max, ref_y)
            ref_color = "#F59E0B" if self._oracle.is_exact else "#38BDF8"
            self._ref_line = pg.InfiniteLine(
                pos=ref_y,
                angle=0,
                movable=False,
                pen=pg.mkPen(ref_color, width=1.6, style=Qt.PenStyle.DashLine),
            )
            self._ref_line.setZValue(4)
            self._plot_widget.addItem(self._ref_line)

            tag_prefix = "Exact OPT" if self._oracle.is_exact else "Cận Dantzig LP"
            lbl_item = pg.TextItem(
                text=f"{tag_prefix}: {ref_y:,.1f}",
                color=ref_color,
                anchor=(1.0, 1.05),
            )
            lbl_item.setFont(make_ui_font(9.5, QFont.Weight.Bold))
            lbl_item.setPos(all_x_max, ref_y)
            lbl_item.setZValue(6)
            self._oracle_label_item = lbl_item
            self._plot_widget.addItem(lbl_item)

        # Đánh dấu các điểm kích hoạt Tái nung nhiệt Reheating của SA + Local Beam
        hyb_xy = self._plotted_xy.get("SA + Local Beam")
        hyb_reheats = self._reheat_steps.get("SA + Local Beam", [])
        if (
            hyb_xy is not None
            and hyb_reheats
            and self._series_visible.get("SA + Local Beam", True)
        ):
            hx, hy = hyb_xy
            valid_idx = [
                min(len(hx) - 1, max(0, step - 1))
                for step in hyb_reheats
                if 1 <= step <= len(hx)
            ]
            if valid_idx:
                rx = np.asarray([hx[i] for i in valid_idx], dtype=float)
                ry = np.asarray([hy[i] for i in valid_idx], dtype=float)
                marker = pg.ScatterPlotItem(
                    x=rx,
                    y=ry,
                    symbol="d",
                    size=8.5,
                    pen=pg.mkPen("#101712", width=1.1),
                    brush=pg.mkBrush(T.HYBRID_LIME),
                )
                marker.setZValue(8)
                self._reheat_marker_item = marker
                self._plot_widget.addItem(marker)

        if not np.isfinite(all_y_min) or not np.isfinite(all_y_max):
            return

        self._plot_widget.enableAutoRange(enable=False)
        y_span = max(1.0 if not self._xray_mode else 4.0, all_y_max - all_y_min)
        x_min = 0.0 if mode_key in ("norm", "time") else max(0.0, all_x_min)
        if all_x_max <= x_min:
            all_x_max = x_min + 1.0
        self._plot_widget.setXRange(x_min, all_x_max, padding=0.02)
        self._plot_widget.setYRange(
            max(0.0, all_y_min - y_span * 0.08) if self._xray_mode else (all_y_min - y_span * 0.08),
            all_y_max + y_span * 0.12,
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

        if self._highlighted_algo is not None:
            pinned = self._highlighted_algo
            self._highlighted_algo = None
            self.set_highlighted_algorithm(pinned)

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
        self._axis_mode_idx = (self._axis_mode_idx + 1) % len(self._AXIS_MODES)
        _, btn_label, _ = self._AXIS_MODES[self._axis_mode_idx]
        self._axis_mode_btn.setText(btn_label)
        self._axis_mode_btn.updateGeometry()
        if self._raw_histories:
            self._render_curves(animate_reveal=True)

    @Slot(bool)
    def _on_xray_toggled(self, checked: bool) -> None:
        self._xray_mode = bool(checked)
        self._sync_chart_title()
        if self._raw_histories:
            self._render_curves(animate_reveal=True)

    def _on_toggle_series(self, algo_name: str, visible: bool) -> None:
        self._series_visible[algo_name] = visible
        curve = self._plot_items.get(algo_name)
        if curve is not None:
            curve.setVisible(visible)
        if algo_name == "SA + Local Beam" and self._reheat_marker_item is not None:
            self._reheat_marker_item.setVisible(visible)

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

        mode_key = self._AXIS_MODES[self._axis_mode_idx][0]
        if mode_key == "norm":
            header_text = f"Tiến trình {max(0.0, min(100.0, x_val)):.1f}%"
        elif mode_key == "nfe":
            header_text = f"Ngân sách {max(1, int(round(x_val))):,} NFE"
        elif mode_key == "time":
            header_text = f"Thời gian {max(0.0, x_val):.1f} ms"
        else:
            header_text = f"Vòng lặp {max(1, int(round(x_val)))}"

        html_rows: list[str] = []
        pal = T.palette_for(self)
        if (
            not self._xray_mode
            and self._oracle is not None
            and self._oracle.reference_value > 0.0
        ):
            ref_tag = "Exact OPT" if self._oracle.is_exact else "Dantzig LP"
            ref_c = "#F59E0B" if self._oracle.is_exact else "#38BDF8"
            html_rows.append(
                f'<span style="color:{ref_c};">◆</span> '
                f'<span style="color:{pal.text_soft};">{ref_tag}:</span> '
                f'<b style="color:{ref_c};">{self._oracle.reference_value:,.2f}</b>'
            )

        for algo_name, style in SERIES_STYLES.items():
            if not self._series_visible.get(algo_name, True):
                continue
            xy = self._plotted_xy.get(algo_name)
            if xy is None:
                continue
            x_arr, y_arr = xy
            idx = int(np.searchsorted(x_arr, x_val))
            idx = max(0, min(len(y_arr) - 1, idx))
            if self._xray_mode:
                val_str = f"{y_arr[idx]:.1f}% Hamming"
            elif self._oracle is not None and self._oracle.reference_value > 0.0:
                gap = self._oracle.optimality_gap_pct(float(y_arr[idx]))
                val_str = f"{y_arr[idx]:,.1f} (-{gap:.2f}%)"
            else:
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

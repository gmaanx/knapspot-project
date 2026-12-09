"""Interactive responsive banners for Spotify Pareto Frontier & Disjoint Multi-Episode modes."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from services.csv_service import format_duration_mmss
from services.spotify_optimizer import EpisodePack, ParetoPointResult
from ui import theme as T
from ui.animations import InvertingPillButton, make_table_mono_font, make_ui_font
from ui.widgets.elided_label import ElidedLabel


class _ParetoCurveCanvas(QWidget):
    """Interactive 2D Pareto trade-off curve (X: Hit appeal, Y: Discovery & Rarity)."""

    point_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumWidth(196)
        self.setMaximumWidth(250)
        self.setFixedHeight(78)
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self._points: list[ParetoPointResult] = []
        self._active_idx = 0
        self._hover_idx = -1
        self._node_positions: list[QPointF] = []
        self._axis_font = make_ui_font(9.5, QFont.Weight.DemiBold)

    def set_points(self, points: list[ParetoPointResult], active_idx: int) -> None:
        self._points = list(points)
        self._active_idx = active_idx
        self._hover_idx = -1
        self.update()

    def set_active_index(self, active_idx: int) -> None:
        self._active_idx = active_idx
        self.update()

    def _compute_nodes(self) -> list[QPointF]:
        if not self._points:
            return []
        pad_l, pad_r, pad_t, pad_b = 16.0, 14.0, 12.0, 18.0
        w = max(20.0, float(self.width()) - pad_l - pad_r)
        h = max(16.0, float(self.height()) - pad_t - pad_b)

        xs = [pt.hit_avg for pt in self._points]
        ys = [pt.gem_avg for pt in self._points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)

        coords: list[QPointF] = []
        n = len(self._points)
        for i, pt in enumerate(self._points):
            nx = (pt.hit_avg - min_x) / span_x if max_x > min_x else (1.0 - i / max(1, n - 1))
            ny = (pt.gem_avg - min_y) / span_y if max_y > min_y else (i / max(1, n - 1))
            px = pad_l + nx * w
            py = pad_t + (1.0 - ny) * h
            coords.append(QPointF(px, py))
        return coords

    def _hit_test(self, pos: QPointF) -> int:
        best_i = -1
        best_d = 15.0
        for idx, pt in enumerate(self._node_positions):
            d = ((pos.x() - pt.x()) ** 2 + (pos.y() - pt.y()) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    def mouseMoveEvent(self, event) -> None:
        idx = self._hit_test(event.position())
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if idx >= 0
                else Qt.CursorShape.ArrowCursor
            )
            if 0 <= idx < len(self._points):
                p = self._points[idx]
                self.setToolTip(
                    f"{p.title} — {p.selected_count} bài ({format_duration_mmss(p.total_weight)}) · {p.unique_artists} ca sĩ khác nhau"
                )
            else:
                self.setToolTip("")
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_idx = -1
        self.unsetCursor()
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_test(event.position())
            if idx >= 0:
                self.point_clicked.emit(idx)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        pal = T.PALETTES[1]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        box = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(box, 10.0, 10.0)
        painter.fillPath(bg_path, QColor("#FFFFFF"))
        painter.setPen(QPen(QColor(pal.line), 1.0))
        painter.drawPath(bg_path)

        nodes = self._compute_nodes()
        self._node_positions = nodes
        if not nodes:
            painter.end()
            return

        # Subtle axis captions
        painter.setFont(self._axis_font)
        painter.setPen(QColor(pal.faint))
        painter.drawText(
            QRectF(8.0, float(self.height()) - 15.0, float(self.width()) - 16.0, 13.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "Nhạc quen →",
        )
        painter.drawText(
            QRectF(8.0, float(self.height()) - 15.0, float(self.width()) - 16.0, 13.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "↑ Nhạc lạ",
        )

        # Area fill + smooth frontier polyline sorted left-to-right
        ordered = sorted(nodes, key=lambda p: p.x())
        if len(ordered) >= 2:
            area = QPainterPath()
            base_y = float(self.height()) - 17.0
            area.moveTo(ordered[0].x(), base_y)
            for pt in ordered:
                area.lineTo(pt)
            area.lineTo(ordered[-1].x(), base_y)
            area.closeSubpath()
            grad = QLinearGradient(0.0, 8.0, 0.0, base_y)
            grad.setColorAt(0.0, QColor(144, 222, 47, 68))
            grad.setColorAt(1.0, QColor(144, 222, 47, 6))
            painter.fillPath(area, grad)

            curve = QPainterPath()
            curve.moveTo(ordered[0])
            for pt in ordered[1:]:
                curve.lineTo(pt)
            painter.setPen(QPen(QColor("#72C41B"), 2.0))
            painter.drawPath(curve)

        for idx, pt in enumerate(nodes):
            active = idx == self._active_idx
            hovered = idx == self._hover_idx
            is_vikor = idx < len(self._points) and self._points[idx].is_vikor_compromise
            if is_vikor:
                painter.setPen(QPen(QColor("#F59E0B"), 1.6, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(pt, 9.8, 9.8)
            if active:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(144, 222, 47, 78))
                painter.drawEllipse(pt, 8.2, 8.2)
                painter.setPen(QPen(QColor("#111A13"), 1.8))
                painter.setBrush(QColor("#90DE2F"))
                painter.drawEllipse(pt, 4.8, 4.8)
            else:
                r = 4.3 if (hovered or is_vikor) else 3.5
                painter.setPen(QPen(QColor("#D97706" if is_vikor else "#2B6906"), 1.5))
                painter.setBrush(QColor("#FEF3C7" if is_vikor else "#FFFFFF"))
                painter.drawEllipse(pt, r, r)

        painter.end()


class _ParetoOptionCard(QPushButton):
    """Compact responsive trade-off card for one Pareto frontier point."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._point: ParetoPointResult | None = None
        self._selected = False
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(78)
        self.setMinimumWidth(92)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._f_title = make_ui_font(11.5, QFont.Weight.Bold)
        self._f_mono = make_table_mono_font(10.5, bold=True)
        self._f_sub = make_ui_font(10, QFont.Weight.Medium)

    def bind_point(self, point: ParetoPointResult, selected: bool) -> None:
        self._point = point
        self._selected = selected
        vikor_line = (
            f"\n★ Nghiệm thỏa hiệp đa tiêu chí VIKOR tối ưu (Q = {point.vikor_q:.3f})"
            if point.is_vikor_compromise
            else f"\nChỉ số thỏa hiệp VIKOR Q = {point.vikor_q:.3f}"
        )
        self.setToolTip(
            f"{point.title} (λ = {point.lambda_weight:.2f})\n"
            f"Thời lượng: {point.selected_count} bài ({format_duration_mmss(point.total_weight)})\n"
            f"Đa dạng: {point.unique_artists} ca sĩ khác nhau"
            f"{vikor_line}"
        )
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        self._selected = selected
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        if self._point is None:
            return
        pal = T.PALETTES[1]
        p = self._point
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 10.0, 10.0)

        if self._selected:
            painter.fillPath(path, QColor("#EAF9D8"))
            painter.setPen(QPen(QColor("#6EC218"), 1.5))
        elif self._hovered:
            painter.fillPath(path, QColor("#FFFFFF"))
            painter.setPen(QPen(QColor(pal.line_strong), 1.1))
        else:
            painter.fillPath(path, QColor("#FFFFFF"))
            painter.setPen(QPen(QColor(pal.line), 1.0))
        painter.drawPath(path)

        pad_x = 9.0
        avail_w = max(20.0, rect.width() - pad_x * 2.0)

        painter.setFont(self._f_title)
        painter.setPen(QColor(pal.accent_text if self._selected else pal.text))
        t_lbl = painter.fontMetrics().elidedText(
            p.short_label, Qt.TextElideMode.ElideRight, int(avail_w)
        )
        painter.drawText(
            QRectF(pad_x, 8.0, avail_w, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            t_lbl,
        )

        painter.setFont(self._f_mono)
        painter.setPen(QColor(pal.text_soft))
        metrics = f"{p.selected_count} bài · {format_duration_mmss(p.total_weight)}"
        painter.drawText(
            QRectF(pad_x, 30.0, avail_w, 17.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                metrics, Qt.TextElideMode.ElideRight, int(avail_w)
            ),
        )

        painter.setFont(self._f_sub)
        if p.is_vikor_compromise:
            painter.setPen(QColor("#B45309"))
            sub = f"★ VIKOR · {p.unique_artists} ca sĩ"
        else:
            painter.setPen(QColor(pal.muted))
            sub = f"Q={p.vikor_q:.2f} · {p.unique_artists} ca sĩ"
        painter.drawText(
            QRectF(pad_x, 50.0, avail_w, 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                sub, Qt.TextElideMode.ElideRight, int(avail_w)
            ),
        )
        painter.end()


class ParetoFrontierBanner(QFrame):
    """Interactive Pareto trade-off selector combining 2D curve + responsive cards."""

    point_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "ParetoFrontierBanner {"
            " background-color: #F3F8F0;"
            " border: 1px solid #D6E3D1;"
            " border-radius: 12px;"
            " }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        self._canvas = _ParetoCurveCanvas(self)
        self._canvas.point_clicked.connect(self._on_pick)
        lay.addWidget(self._canvas, 0)

        self._cards_row = QHBoxLayout()
        self._cards_row.setSpacing(6)
        self._cards: list[_ParetoOptionCard] = []
        lay.addLayout(self._cards_row, 1)

    def set_suite_points(
        self, points: list[ParetoPointResult], active_idx: int = 2
    ) -> None:
        while len(self._cards) < len(points):
            idx = len(self._cards)
            c = _ParetoOptionCard(self)
            c.clicked.connect(lambda checked=False, i=idx: self._on_pick(i))
            self._cards.append(c)
            self._cards_row.addWidget(c, 1)

        for i, card_w in enumerate(self._cards):
            if i < len(points):
                card_w.setVisible(True)
                card_w.bind_point(points[i], selected=(i == active_idx))
            else:
                card_w.setVisible(False)

        self._canvas.set_points(points, active_idx)

    def set_active_index(self, active_idx: int) -> None:
        self._canvas.set_active_index(active_idx)
        for i, card_w in enumerate(self._cards):
            if card_w.isVisible():
                card_w.set_selected_state(i == active_idx)

    @Slot(int)
    def _on_pick(self, idx: int) -> None:
        self.set_active_index(idx)
        self.point_selected.emit(idx)


class _EpisodeChip(QPushButton):
    """Compact pill button representing one non-overlapping episode."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pack: EpisodePack | None = None
        self._selected = False
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(36)
        self.setMinimumWidth(114)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._f_num = make_ui_font(11.5, QFont.Weight.Bold)
        self._f_meta = make_table_mono_font(10.5, bold=False)

    def bind_pack(self, pack: EpisodePack, selected: bool) -> None:
        self._pack = pack
        self._selected = selected
        self.setToolTip(
            f"Phần {pack.episode_number}: gồm {pack.track_count} bài hát "
            f"(tổng thời lượng {format_duration_mmss(pack.total_weight)})"
        )
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        if self._pack is None:
            return
        pal = T.PALETTES[1]
        ep = self._pack
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)

        if self._selected:
            painter.fillPath(path, QColor("#121B14"))
            painter.setPen(QPen(QColor("#90DE2F"), 1.3))
            fg_main = QColor("#B2F650")
            fg_sub = QColor("#E2EFE4")
            bar_c = QColor("#90DE2F")
        elif self._hovered:
            painter.fillPath(path, QColor("#EAF8D8"))
            painter.setPen(QPen(QColor("#72C41B"), 1.0))
            fg_main = QColor(pal.text)
            fg_sub = QColor(pal.text_soft)
            bar_c = QColor("#72C41B")
        else:
            painter.fillPath(path, QColor("#FFFFFF"))
            painter.setPen(QPen(QColor(pal.line), 1.0))
            fg_main = QColor(pal.text)
            fg_sub = QColor(pal.muted)
            bar_c = QColor(114, 196, 27, 130)
        painter.drawPath(path)

        # Mini utilization progress underline clipped inside pill
        painter.save()
        painter.setClipPath(path)
        ratio = max(0.0, min(1.0, ep.utilization_pct / 100.0))
        painter.fillRect(
            QRectF(rect.left(), rect.bottom() - 2.6, rect.width() * ratio, 2.6),
            bar_c,
        )
        painter.restore()

        pad_x = 9.0
        avail = max(20.0, rect.width() - pad_x * 2.0)
        painter.setFont(self._f_num)
        painter.setPen(fg_main)
        left_txt = f"Phần {ep.episode_number} · {ep.track_count} bài"
        painter.drawText(
            QRectF(pad_x, 0.0, avail * 0.68, rect.height() - 2.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(
                left_txt, Qt.TextElideMode.ElideRight, int(avail * 0.68)
            ),
        )

        painter.setFont(self._f_meta)
        painter.setPen(fg_sub)
        right_txt = format_duration_mmss(ep.total_weight)
        painter.drawText(
            QRectF(pad_x + avail * 0.64, 0.0, avail * 0.36, rect.height() - 2.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            right_txt,
        )
        painter.end()


class ResponsiveEpisodeBanner(QFrame):
    """Auto-reflowing responsive selector for 1 to 200+ disjoint playlist episodes."""

    episode_selected = Signal(int)
    export_series_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "ResponsiveEpisodeBanner {"
            " background-color: #F3F8F0;"
            " border: 1px solid #D6E3D1;"
            " border-radius: 12px;"
            " }"
        )
        self._episodes: list[EpisodePack] = []
        self._active_idx = 0
        self._current_cols = 0
        self._chips: list[_EpisodeChip] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(7)

        # Top control row: summary + prev/next stepper + export all CSV
        top = QHBoxLayout()
        top.setSpacing(6)
        self._summary_lbl = ElidedLabel("", self)
        self._summary_lbl.setFont(make_ui_font(11.5, QFont.Weight.DemiBold))
        self._summary_lbl.setStyleSheet("color: #203824; background: transparent;")
        top.addWidget(self._summary_lbl, 1)

        self._prev_btn = InvertingPillButton(
            "‹", tone="dark_outline", pill_height=24, parent=self
        )
        self._prev_btn.setFixedWidth(28)
        self._prev_btn.setToolTip("Xem phần trước")
        self._prev_btn.clicked.connect(lambda: self._step(-1))
        top.addWidget(self._prev_btn)

        self._pos_lbl = QLabel("1 / 1", self)
        self._pos_lbl.setFont(make_table_mono_font(11, bold=True))
        self._pos_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pos_lbl.setMinimumWidth(56)
        self._pos_lbl.setStyleSheet("color: #0F1711; background: transparent;")
        top.addWidget(self._pos_lbl)

        self._next_btn = InvertingPillButton(
            "›", tone="dark_outline", pill_height=24, parent=self
        )
        self._next_btn.setFixedWidth(28)
        self._next_btn.setToolTip("Xem phần tiếp theo")
        self._next_btn.clicked.connect(lambda: self._step(1))
        top.addWidget(self._next_btn)

        self._export_all_btn = InvertingPillButton(
            "Lưu tất cả về máy (CSV)",
            tone="dark_outline",
            pill_height=24,
            icon_name="export",
            parent=self,
        )
        self._export_all_btn.setToolTip("Lưu toàn bộ các phần nhạc đã chia ra tệp CSV")
        self._export_all_btn.clicked.connect(self.export_series_requested.emit)
        top.addWidget(self._export_all_btn)
        root.addLayout(top)

        # Responsive scroll viewport with auto-reflowing grid
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget {"
            " background: transparent; border: none; }"
        )

        self._grid_host = QWidget(self._scroll)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 2, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(6)
        self._scroll.setWidget(self._grid_host)
        root.addWidget(self._scroll)

    def set_series(
        self,
        episodes: list[EpisodePack],
        packed_count: int,
        pool_count: int,
        active_idx: int = 0,
    ) -> None:
        self._episodes = list(episodes)
        self._packed_count = packed_count
        self._pool_count = pool_count
        self._active_idx = max(0, min(active_idx, max(0, len(episodes) - 1)))
        self._current_cols = 0

        while len(self._chips) < len(episodes):
            idx = len(self._chips)
            chip = _EpisodeChip(self._grid_host)
            chip.clicked.connect(lambda checked=False, i=idx: self._select_index(i))
            self._chips.append(chip)

        for i, chip in enumerate(self._chips):
            if i < len(episodes):
                chip.bind_pack(episodes[i], selected=(i == self._active_idx))
                chip.setVisible(True)
            else:
                chip.setVisible(False)

        self._reflow_grid(force=True)
        self._sync_header()

    def _compute_target_cols(self) -> int:
        n = len(self._episodes)
        if n <= 1:
            return 1
        avail_w = max(240, self._scroll.viewport().width() or (self.width() - 28))
        raw_cols = max(1, (avail_w + 6) // (154 + 6))
        return max(1, min(n, raw_cols))

    def _reflow_grid(self, force: bool = False) -> None:
        n = len(self._episodes)
        if n == 0:
            self._scroll.setFixedHeight(40)
            return
        cols = self._compute_target_cols()
        if not force and cols == self._current_cols:
            return
        prev_cols = max(self._current_cols, self._grid.columnCount())
        self._current_cols = cols

        while self._grid.count():
            self._grid.takeAt(0)

        for c in range(max(cols, prev_cols)):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)

        for idx in range(n):
            r, c = divmod(idx, cols)
            self._grid.addWidget(self._chips[idx], r, c)

        rows = (n + cols - 1) // cols
        row_h = 36
        exact_h = rows * row_h + max(0, rows - 1) * 6 + 2
        # 1 row -> 38px; 2 rows -> 80px; 3+ rows -> cap at 86px with smooth scroll!
        self._scroll.setFixedHeight(min(86, exact_h))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._episodes:
            self._reflow_grid(force=False)

    def _sync_header(self) -> None:
        n = len(self._episodes)
        if n == 0:
            self._summary_lbl.setText("Chưa có phần nhạc nào đủ thời lượng")
            self._pos_lbl.setText("0 / 0")
            self._prev_btn.setEnabled(False)
            self._next_btn.setEnabled(False)
            return
        ep = self._episodes[self._active_idx]
        self._summary_lbl.setText(
            f"Chia được {n} phần không lặp bài ({self._packed_count:,}/{self._pool_count:,} bài) · "
            f"Đang xem Phần {ep.episode_number}: {ep.track_count} bài ({format_duration_mmss(ep.total_weight)})"
        )
        self._pos_lbl.setText(f"{self._active_idx + 1} / {n}")
        self._prev_btn.setEnabled(self._active_idx > 0)
        self._next_btn.setEnabled(self._active_idx < n - 1)
        if 0 <= self._active_idx < len(self._chips):
            self._scroll.ensureWidgetVisible(self._chips[self._active_idx], 8, 8)

    def _step(self, delta: int) -> None:
        new_idx = self._active_idx + delta
        if 0 <= new_idx < len(self._episodes):
            self._select_index(new_idx)

    @Slot(int)
    def _select_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._episodes)):
            return
        self._active_idx = idx
        for i, chip in enumerate(self._chips[: len(self._episodes)]):
            chip.set_selected_state(i == idx)
        self._sync_header()
        self.episode_selected.emit(idx)

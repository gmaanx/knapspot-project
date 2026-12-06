from __future__ import annotations

import re
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.firefly import FireflyConfig
from core.knapsack import KnapsackProblem
from core.local_beam import LocalBeamConfig
from core.simulated_annealing import SimulatedAnnealingConfig
from services.benchmark import (
    BenchmarkSuiteResult,
    CorrelationType,
    generate_synthetic_dataset,
    run_benchmark_suite,
)
from services.csv_service import (
    build_spotify_knapsack,
    export_benchmark_results_csv,
    load_tracks_from_csv,
)
from ui import theme as T
from ui.animations import (
    AnimatedProgressBar,
    BentoTableWidget,
    InvertingPillButton,
    make_table_mono_font,
    make_ui_font,
)
from ui.liquid import AlgoVesselCard, LiquidSegmented, LiquidVessel
from ui.widgets.chrome import StudioDialog, card, hairline, label
from ui.widgets.convergence_chart import ConvergenceChartWidget
from ui.widgets.elided_label import ElidedLabel

SAMPLE_CSV_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "sample_500_tracks.csv"
)

_CORR_LABELS: dict[CorrelationType, str] = {
    CorrelationType.UNCORRELATED: "Giá trị độc lập với trọng lượng",
    CorrelationType.WEAKLY_CORRELATED: "Tương quan yếu",
    CorrelationType.STRONGLY_CORRELATED: "Tương quan mạnh",
}

_PROGRESS_RE = re.compile(r"^(Running|Completed) (.+) · Run (\d+)/(\d+)$")


class _BenchmarkWorker(QObject):
    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        problem: KnapsackProblem,
        sa_config: SimulatedAnnealingConfig,
        beam_config: LocalBeamConfig,
        firefly_config: FireflyConfig,
        num_runs: int,
        base_seed: int,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._problem = problem
        self._sa_config = sa_config
        self._beam_config = beam_config
        self._firefly_config = firefly_config
        self._num_runs = num_runs
        self._base_seed = base_seed
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            suite = run_benchmark_suite(
                problem=self._problem,
                sa_config=self._sa_config,
                beam_config=self._beam_config,
                firefly_config=self._firefly_config,
                num_runs=self._num_runs,
                base_seed=self._base_seed,
                progress_callback=lambda done, total, msg: self.progress.emit(
                    done, total, msg
                ),
                cancel_event=self._cancel_event,
            )
            self.completed.emit(suite)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class _HyperparamsDialog(StudioDialog):
    def __init__(
        self,
        sa_cfg: SimulatedAnnealingConfig,
        beam_cfg: LocalBeamConfig,
        fa_cfg: FireflyConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Siêu tham số",
            "",
            width=720,
            parent=parent,
        )

        cols = QHBoxLayout()
        cols.setSpacing(12)
        sa, beam, firefly = T.ALGOS

        sa_panel, sa_grid = self._make_group(sa)
        self.sa_temp = self._dbl_spin(10.0, 50000.0, sa_cfg.initial_temp, 100.0, 1)
        self.sa_cool = self._dbl_spin(0.800, 0.999, sa_cfg.cooling_rate, 0.002, 4)
        self.sa_iters = self._int_spin(50, 5000, sa_cfg.max_iterations, 50)
        self._add_row(sa_grid, 0, "Nhiệt độ đầu T₀", self.sa_temp)
        self._add_row(sa_grid, 1, "Hệ số nguội α", self.sa_cool)
        self._add_row(sa_grid, 2, "Số vòng lặp", self.sa_iters)
        cols.addWidget(sa_panel, 1)

        beam_panel, beam_grid = self._make_group(beam)
        self.beam_k = self._int_spin(2, 40, beam_cfg.beam_width, 1)
        self.beam_iters = self._int_spin(20, 1500, beam_cfg.max_iterations, 20)
        self.beam_stag = self._int_spin(3, 100, beam_cfg.stagnation_limit, 1)
        self._add_row(beam_grid, 0, "Độ rộng chùm k", self.beam_k)
        self._add_row(beam_grid, 1, "Số thế hệ", self.beam_iters)
        self._add_row(beam_grid, 2, "Ngưỡng trì trệ", self.beam_stag)
        cols.addWidget(beam_panel, 1)

        fa_panel, fa_grid = self._make_group(firefly)
        self.fa_pop = self._int_spin(6, 60, fa_cfg.population_size, 2)
        self.fa_iters = self._int_spin(20, 600, fa_cfg.max_iterations, 10)
        self.fa_beta0 = self._dbl_spin(0.10, 3.00, fa_cfg.beta0, 0.10, 2)
        self.fa_gamma = self._dbl_spin(0.01, 5.00, fa_cfg.gamma, 0.05, 2)
        self.fa_alpha = self._dbl_spin(0.05, 1.50, fa_cfg.alpha, 0.05, 2)
        self._add_row(fa_grid, 0, "Cỡ quần thể", self.fa_pop)
        self._add_row(fa_grid, 1, "Số thế hệ", self.fa_iters)
        self._add_row(fa_grid, 2, "Độ hấp dẫn β₀", self.fa_beta0)
        self._add_row(fa_grid, 3, "Hệ số hấp thụ γ", self.fa_gamma)
        self._add_row(fa_grid, 4, "Nhiễu ngẫu nhiên α", self.fa_alpha)
        cols.addWidget(fa_panel, 1)
        self.body.addLayout(cols)

        reset_btn = InvertingPillButton(
            "Khôi phục mặc định", tone="ghost", pill_height=34, parent=self
        )
        reset_btn.clicked.connect(self._reset_defaults)
        self.footer.insertWidget(0, reset_btn)

        cancel_btn = InvertingPillButton(
            "Hủy", tone="dark_outline", pill_height=34, parent=self
        )
        cancel_btn.clicked.connect(self.reject)
        self.footer.addWidget(cancel_btn)

        save_btn = InvertingPillButton(
            "Lưu tham số", tone="lime", pill_height=34, parent=self
        )
        save_btn.setDefault(True)
        save_btn.clicked.connect(self.accept)
        self.footer.addWidget(save_btn)

    def _make_group(self, algo: T.Algo) -> tuple[QFrame, QGridLayout]:
        box = QFrame(self)
        box.setObjectName("SubPanel")
        vbox = QVBoxLayout(box)
        vbox.setContentsMargins(14, 13, 14, 14)
        vbox.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        dot = label("●", "Faint", box)
        dot.setStyleSheet(f"color: {algo.color}; font-size: 10px;")
        head.addWidget(dot)
        head.addWidget(label(algo.label, "FactValue", box), 1)
        vbox.addLayout(head)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 1)
        vbox.addLayout(grid)
        vbox.addStretch()
        return box, grid

    def _int_spin(self, low: int, high: int, val: int, step: int) -> QSpinBox:
        sp = QSpinBox(self)
        sp.lineEdit().setTextMargins(8, 0, 0, 0)
        sp.setRange(low, high)
        sp.setSingleStep(step)
        sp.setValue(val)
        sp.setFixedWidth(92)
        return sp

    def _dbl_spin(
        self, low: float, high: float, val: float, step: float, dec: int
    ) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(self)
        sp.lineEdit().setTextMargins(8, 0, 0, 0)
        sp.setRange(low, high)
        sp.setSingleStep(step)
        sp.setDecimals(dec)
        sp.setValue(val)
        sp.setFixedWidth(92)
        return sp

    def _add_row(
        self, grid: QGridLayout, r: int, label_text: str, widget: QWidget
    ) -> None:
        lbl = label(label_text, "Muted", self)
        lbl.setBuddy(widget)
        widget.setAccessibleName(label_text)
        grid.addWidget(lbl, r, 0)
        grid.addWidget(widget, r, 1)

    @Slot()
    def _reset_defaults(self) -> None:
        self.sa_temp.setValue(1000.0)
        self.sa_cool.setValue(0.992)
        self.sa_iters.setValue(800)
        self.beam_k.setValue(8)
        self.beam_iters.setValue(200)
        self.beam_stag.setValue(15)
        self.fa_pop.setValue(20)
        self.fa_iters.setValue(120)
        self.fa_beta0.setValue(1.00)
        self.fa_gamma.setValue(0.50)
        self.fa_alpha.setValue(0.25)

    def configs(
        self,
    ) -> tuple[SimulatedAnnealingConfig, LocalBeamConfig, FireflyConfig]:
        return (
            SimulatedAnnealingConfig(
                initial_temp=self.sa_temp.value(),
                cooling_rate=self.sa_cool.value(),
                max_iterations=self.sa_iters.value(),
            ),
            LocalBeamConfig(
                beam_width=self.beam_k.value(),
                max_iterations=self.beam_iters.value(),
                stagnation_limit=self.beam_stag.value(),
            ),
            FireflyConfig(
                population_size=self.fa_pop.value(),
                max_iterations=self.fa_iters.value(),
                beta0=self.fa_beta0.value(),
                gamma=self.fa_gamma.value(),
                alpha=self.fa_alpha.value(),
            ),
        )


class BenchmarkTab(QWidget):
    state_changed = Signal()
    toast_requested = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = T.PALETTES[0]
        T.bind_widget_palette(self, 0)
        self.setStyleSheet(T.get_stylesheet(0))

        self._thread: QThread | None = None
        self._worker: _BenchmarkWorker | None = None
        self._cancel_event = Event()
        self._last_suite: BenchmarkSuiteResult | None = None
        self._pinned_algo: str | None = None

        self._dataset_kind = "synthetic"
        self._dataset_size = 200
        self._correlation = CorrelationType.UNCORRELATED
        self._selected_runs = 5
        self._capacity_ratio = 0.0

        self._sa_cfg = SimulatedAnnealingConfig()
        self._beam_cfg = LocalBeamConfig()
        self._fa_cfg = FireflyConfig()

        self._cards: dict[str, AlgoVesselCard] = {}

        self._build_ui()
        self._sync_dataset_controls()
        self._refresh_summary_card()

    def is_running(self) -> bool:
        return self._thread is not None

    def can_export(self) -> bool:
        return self._last_suite is not None and not self.is_running()

    def refresh_theme(self) -> None:
        return

    def play_intro(self) -> None:
        """Let the capacity vessel fill once when the window first appears."""
        self._capacity_vessel.set_level(0.0, animate=False)
        self._capacity_vessel.set_level(self._capacity_ratio)

    # ── Layout (Dashboard V14 Asymmetric Multi-Cell Bento Grid) ─────────
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 2, 18, 18)
        root.setSpacing(12)

        head_wrap = QWidget(self)
        head_wrap.setFixedHeight(32)
        head_row = QHBoxLayout(head_wrap)
        head_row.setContentsMargins(4, 0, 4, 0)
        head_row.addWidget(label("Đối sánh thuật toán", "PageTitle", head_wrap))
        head_row.addStretch(1)
        root.addWidget(head_wrap)

        # Row 1 (Overview 3-Column Bento Grid: Control Card | 2x2 Stat Quad | Convergence Chart)
        top_bento = QHBoxLayout()
        top_bento.setSpacing(13)

        top_bento.addWidget(self._build_control_card())
        top_bento.addLayout(self._build_stat_quad(), 0)

        self._chart = ConvergenceChartWidget(self)
        top_bento.addWidget(self._chart, 1)
        root.addLayout(top_bento, 1)

        # Row 2 (2-Column Asymmetric Bento Grid: Capacity/Progress Card | Wide Leaderboard Table)
        bottom_bento = QHBoxLayout()
        bottom_bento.setSpacing(13)
        bottom_bento.addWidget(self._build_capacity_progress_card())
        bottom_bento.addWidget(self._build_leaderboard_card(), 1)
        root.addLayout(bottom_bento)

    def _build_stat_quad(self) -> QGridLayout:
        quad = QGridLayout()
        quad.setContentsMargins(0, 0, 0, 0)
        quad.setHorizontalSpacing(11)
        quad.setVerticalSpacing(11)

        positions = ((0, 0), (0, 1), (1, 0))
        for (r, c), algo in zip(positions, T.ALGOS):
            vessel_card = AlgoVesselCard(
                algo, interactive=True, compact=True, parent=self
            )
            vessel_card.setFixedWidth(182)
            vessel_card.setToolTip(
                "Rê/bấm để soi đường hội tụ · Nhấp đúp để chỉnh siêu tham số"
            )
            vessel_card.hovered_changed.connect(
                lambda entered, key=algo.key: self._on_algo_card_hover(key, entered)
            )
            vessel_card.clicked.connect(
                lambda checked=False, key=algo.key: self._on_algo_card_clicked(key)
            )
            vessel_card.double_clicked.connect(self._open_hyperparams_dialog)
            self._cards[algo.key] = vessel_card
            quad.addWidget(vessel_card, r, c)

        summary_algo = T.Algo(
            key="__speed_summary__",
            short="Tốc độ",
            label="Tốc độ",
            color=self._pal.accent,
            technique="",
        )
        self._speed_card = AlgoVesselCard(summary_algo, compact=True, parent=self)
        self._speed_card.setFixedWidth(182)
        self._speed_card.double_clicked.connect(self._open_hyperparams_dialog)
        quad.addWidget(self._speed_card, 1, 1)
        return quad

    def _on_algo_card_hover(self, algo_key: str, entered: bool) -> None:
        if self._last_suite is None:
            return
        if entered:
            self._chart.set_highlighted_algorithm(algo_key)
        else:
            self._chart.set_highlighted_algorithm(self._pinned_algo)

    def _on_algo_card_clicked(self, algo_key: str) -> None:
        if self._last_suite is None:
            return
        if self._pinned_algo == algo_key:
            self._pinned_algo = None
        else:
            self._pinned_algo = algo_key
        for k, card_w in self._cards.items():
            card_w.set_selected(k == self._pinned_algo)
        self._chart.set_highlighted_algorithm(self._pinned_algo)

    def _build_control_card(self) -> QFrame:
        config_card = card(self)
        config_card.setFixedWidth(328)
        card_lay = QVBoxLayout(config_card)
        card_lay.setContentsMargins(16, 14, 16, 14)
        card_lay.setSpacing(10)

        top_head = QHBoxLayout()
        top_head.addWidget(label("Cấu hình", "CardTitle", config_card), 1)
        self._runs_hint = label("", "Faint", config_card)
        top_head.addWidget(self._runs_hint)
        card_lay.addLayout(top_head)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        self._run_btn = InvertingPillButton(
            "Chạy thực nghiệm",
            tone="lime",
            pill_height=36,
            icon_name="play",
            parent=config_card,
        )
        self._run_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._run_btn.clicked.connect(self.trigger_run_or_cancel)
        cta_row.addWidget(self._run_btn, 1)

        self._params_btn = InvertingPillButton(
            "Tham số",
            tone="dark_outline",
            pill_height=36,
            icon_name="sliders",
            parent=config_card,
        )
        self._params_btn.setToolTip("Chỉnh siêu tham số của 3 thuật toán")
        self._params_btn.clicked.connect(self._open_hyperparams_dialog)
        cta_row.addWidget(self._params_btn)
        card_lay.addLayout(cta_row)

        # Scrollable compact dataset & experiment settings sub-panel
        self._config_group = QWidget(config_card)
        cfg = QVBoxLayout(self._config_group)
        cfg.setContentsMargins(0, 2, 0, 0)
        cfg.setSpacing(0)

        def field(text: str, control: QWidget, gap_before: int = 10) -> None:
            cfg.addSpacing(gap_before)
            cfg.addWidget(label(text, "FieldLabel", self._config_group))
            cfg.addSpacing(4)
            cfg.addWidget(control)
            control.setAccessibleName(text)

        self._source_mode_chips = LiquidSegmented(
            items=[
                ("Sinh mô phỏng", "synthetic"),
                ("500 bài nhạc", "sample_tracks"),
            ],
            initial_value="synthetic",
            expanding=True,
            chip_height=25,
            parent=self._config_group,
        )
        self._source_mode_chips.selection_changed.connect(self._on_source_mode_changed)
        field("Nguồn dữ liệu", self._source_mode_chips, gap_before=2)

        self._size_chips = LiquidSegmented(
            items=[("50", 50), ("200", 200), ("500", 500), ("1.000", 1000)],
            initial_value=200,
            expanding=True,
            chip_height=25,
            parent=self._config_group,
        )
        self._size_chips.selection_changed.connect(self._on_size_changed)
        field("Số vật phẩm", self._size_chips)

        self._corr_chips = LiquidSegmented(
            items=[
                ("Độc lập", CorrelationType.UNCORRELATED),
                ("Yếu", CorrelationType.WEAKLY_CORRELATED),
                ("Mạnh", CorrelationType.STRONGLY_CORRELATED),
            ],
            initial_value=CorrelationType.UNCORRELATED,
            expanding=True,
            chip_height=25,
            parent=self._config_group,
        )
        self._corr_chips.selection_changed.connect(self._select_correlation)
        field("Tương quan", self._corr_chips)

        spins = QGridLayout()
        spins.setContentsMargins(0, 0, 0, 0)
        spins.setHorizontalSpacing(8)
        spins.setVerticalSpacing(4)

        self._cap_label = label("Tỉ lệ sức chứa", "FieldLabel", self._config_group)
        spins.addWidget(self._cap_label, 0, 0)
        spins.addWidget(label("Seed", "FieldLabel", self._config_group), 0, 1)

        self._cap_spin = QDoubleSpinBox(self._config_group)
        self._cap_spin.lineEdit().setTextMargins(8, 0, 0, 0)
        self._cap_spin.setAccessibleName("Tỉ lệ sức chứa trên tổng trọng lượng")
        self._cap_spin.setRange(0.10, 0.90)
        self._cap_spin.setSingleStep(0.05)
        self._cap_spin.setDecimals(2)
        self._cap_spin.setValue(0.50)
        self._cap_spin.valueChanged.connect(self._refresh_summary_card)
        spins.addWidget(self._cap_spin, 1, 0)

        self._seed_spin = QSpinBox(self._config_group)
        self._seed_spin.lineEdit().setTextMargins(8, 0, 0, 0)
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(42)
        self._seed_spin.setAccessibleName("Seed ngẫu nhiên")
        self._seed_spin.setKeyboardTracking(False)
        self._seed_spin.valueChanged.connect(self._refresh_summary_card)
        spins.addWidget(self._seed_spin, 1, 1)
        cfg.addSpacing(10)
        cfg.addLayout(spins)

        self._run_chips = LiquidSegmented(
            items=[("1 lượt", 1), ("5 lượt", 5), ("10 lượt", 10)],
            initial_value=5,
            expanding=True,
            chip_height=25,
            parent=self._config_group,
        )
        self._run_chips.selection_changed.connect(self._set_run_count)
        field("Số lượt chạy", self._run_chips, gap_before=10)

        scroll = QScrollArea(config_card)
        scroll.setObjectName("SidebarScroll")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        self._config_group.setAutoFillBackground(False)
        cfg.addStretch(1)
        scroll.setWidget(self._config_group)
        card_lay.addWidget(scroll, 1)
        return config_card

    def _build_capacity_progress_card(self) -> QFrame:
        # Bottom-Left Bento Card (modeled on Dashboard V14 "Monthly Spending Limit" card!)
        cap_card = card(self)
        cap_card.setFixedSize(328, 228)
        lay = QVBoxLayout(cap_card)
        lay.setContentsMargins(18, 15, 18, 15)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.addWidget(label("Sức chứa", "CardTitle", cap_card), 1)
        self._cap_share = ElidedLabel("", cap_card)
        self._cap_share.setObjectName("AccentValue")
        head.addWidget(self._cap_share)
        lay.addLayout(head)

        self._cap_value = ElidedLabel("—", cap_card)
        self._cap_value.setFont(make_ui_font(26, QFont.Weight.Bold))
        self._cap_value.setStyleSheet(f"color: {self._pal.text};")
        lay.addWidget(self._cap_value)

        self._cap_items = ElidedLabel("", cap_card)
        self._cap_items.setObjectName("Muted")
        lay.addWidget(self._cap_items)

        lay.addSpacing(4)
        self._capacity_vessel = LiquidVessel(
            self._pal.accent, size=None, horizontal=True, parent=cap_card
        )
        self._capacity_vessel.setFixedHeight(9)
        lay.addWidget(self._capacity_vessel)

        lay.addStretch(1)
        lay.addWidget(hairline(cap_card))
        lay.addSpacing(4)

        self._status_label = ElidedLabel("", cap_card)
        self._status_label.setObjectName("Muted")
        lay.addWidget(self._status_label)

        self._progress_bar = AnimatedProgressBar(height=4, parent=cap_card)
        lay.addWidget(self._progress_bar)
        return cap_card

    def _build_leaderboard_card(self) -> QFrame:
        frame = card(self)
        frame.setFixedHeight(228)

        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(18, 14, 18, 10)
        vbox.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(label("Bảng xếp hạng", "CardTitle", frame), 1)

        self._export_btn = InvertingPillButton(
            "Xuất CSV",
            tone="dark_outline",
            pill_height=30,
            icon_name="export",
            parent=frame,
        )
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self.export_results)
        header.addWidget(self._export_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        vbox.addLayout(header)

        self._table = BentoTableWidget(3, 7, parent=frame)
        self._table.setHorizontalHeaderLabels(
            [
                "Thuật toán",
                "Tốt nhất",
                "Trung bình",
                "Thấp nhất",
                "Độ lệch chuẩn",
                "Lấp đầy túi",
                "Thời gian / lượt",
            ]
        )
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.verticalHeader().hide()
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._table.setShowGrid(False)
        self._table.cellClicked.connect(self._on_table_row_clicked)

        hdr = self._table.horizontalHeader()
        hdr.setMinimumSectionSize(96)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        self._table.horizontalHeaderItem(0).setTextAlignment(left)
        for col in range(1, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
            self._table.horizontalHeaderItem(col).setTextAlignment(right)

        vbox.addWidget(self._table, 1)
        return frame

    # ── Standby state ───────────────────────────────────────────────────
    def _standby_specs(self) -> dict[str, tuple[str, str]]:
        sa, beam, fa = self._sa_cfg, self._beam_cfg, self._fa_cfg
        return {
            "Simulated Annealing": (
                f"T₀ {sa.initial_temp:g} · α {sa.cooling_rate:.3f}",
                f"{sa.max_iterations:,} vòng lặp",
            ),
            "Local Beam Search": (
                f"Chùm k = {beam.beam_width}",
                f"{beam.max_iterations:,} thế hệ · ngưỡng {beam.stagnation_limit}",
            ),
            "Binary Firefly Algorithm": (
                f"Quần thể {fa.population_size} · β₀ {fa.beta0:g}",
                f"{fa.max_iterations:,} thế hệ · γ {fa.gamma:g} · α {fa.alpha:g}",
            ),
        }

    def _show_cards_standby(self) -> None:
        specs = self._standby_specs()
        for algo in T.ALGOS:
            headline, meta = specs[algo.key]
            self._cards[algo.key].show_standby(headline, meta, "")
        self._speed_card.show_standby(
            f"{self._selected_runs * len(T.ALGOS)} lượt",
            "3 thuật toán",
            "",
        )

    def _populate_standby_table(self) -> None:
        self._table.animate_winner_row(-1)
        self._table.setRowCount(len(T.ALGOS))
        name_font = make_ui_font(13, QFont.Weight.DemiBold)
        mono = make_table_mono_font(12, bold=False)
        faint = QColor(T.FAINT)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

        for row, algo in enumerate(T.ALGOS):
            self._table.setRowHeight(row, 40)
            name = QTableWidgetItem(algo.key)
            name.setFont(name_font)
            name.setData(Qt.ItemDataRole.UserRole, algo.color)
            self._table.setItem(row, 0, name)
            for col in range(1, 7):
                item = QTableWidgetItem("—")
                item.setFont(mono)
                item.setForeground(faint)
                item.setTextAlignment(right)
                self._table.setItem(row, col, item)

    @Slot(int, int)
    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        if self._last_suite is None:
            return
        item = self._table.item(row, 0)
        if item is not None:
            self._on_algo_card_clicked(item.text())

    @Slot()
    def _open_hyperparams_dialog(self) -> None:
        if self.is_running():
            return
        dlg = _HyperparamsDialog(
            self._sa_cfg, self._beam_cfg, self._fa_cfg, parent=self
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._sa_cfg, self._beam_cfg, self._fa_cfg = dlg.configs()
            self._refresh_summary_card()
            self.toast_requested.emit("Đã cập nhật bộ siêu tham số", "accent")

    def _refresh_summary_card(self) -> None:
        self._last_suite = None
        self._pinned_algo = None
        self._chart.set_highlighted_algorithm(None)
        self._export_btn.setEnabled(False)
        self._show_cards_standby()
        self._populate_standby_table()

        self._progress_bar.set_running(False)
        self._progress_bar.set_progress(0.0, animate=False)

        try:
            problem = self._build_problem_instance()
        except (OSError, ValueError) as exc:
            self._status_label.setText(f"Lỗi dữ liệu: {exc}")
            return

        total_w = sum(item.weight for item in problem.items)
        ratio = problem.capacity / max(1, total_w)
        avg_density = sum(
            item.value / max(1, item.weight) for item in problem.items
        ) / max(1, len(problem.items))

        self._capacity_ratio = ratio
        self._capacity_vessel.set_level(ratio)
        self._cap_value.setText(f"{problem.capacity:,}")
        self._cap_share.setText(f"{ratio:.0%} · {total_w:,}")
        self._cap_items.setText(
            f"{len(problem.items):,} vật phẩm · mật độ {avg_density:.2f}"
        )
        self._runs_hint.setText(f"{self._selected_runs * len(T.ALGOS)} lượt")
        self._status_label.setText("")
        self._chart.set_problem_preview(problem)
        self.state_changed.emit()

    def _on_source_mode_changed(self, kind: object) -> None:
        self._dataset_kind = str(kind)
        if self._dataset_kind == "sample_tracks":
            self._dataset_size = 500
        else:
            val = self._size_chips.current_value()
            self._dataset_size = int(val) if val is not None else 200
        self._sync_dataset_controls()
        self._refresh_summary_card()

    def _on_size_changed(self, size: object) -> None:
        self._dataset_size = int(size)
        if self._dataset_kind == "synthetic":
            self._refresh_summary_card()

    def _select_correlation(self, corr: object) -> None:
        if isinstance(corr, CorrelationType):
            self._correlation = corr
            self._refresh_summary_card()

    def _set_run_count(self, count: object) -> None:
        self._selected_runs = int(count)
        self._refresh_summary_card()

    def _sync_dataset_controls(self) -> None:
        is_synthetic = self._dataset_kind == "synthetic"
        self._size_chips.set_chips_enabled(is_synthetic)
        self._corr_chips.set_chips_enabled(is_synthetic)
        self._cap_spin.setEnabled(is_synthetic)
        self._cap_label.setText(
            "Tỉ lệ sức chứa" if is_synthetic else "Cố định 60 phút"
        )

    def _build_problem_instance(self) -> KnapsackProblem:
        seed = self._seed_spin.value()
        if self._dataset_kind == "synthetic":
            return generate_synthetic_dataset(
                n_items=self._dataset_size,
                correlation=self._correlation,
                capacity_ratio=self._cap_spin.value(),
                seed=seed,
            )

        tracks = load_tracks_from_csv(SAMPLE_CSV_PATH)
        problem, _, _ = build_spotify_knapsack(
            tracks=tracks,
            target_minutes=60,
            popularity_weight=70.0,
            recency_weight=30.0,
            prefer_newer=True,
            boost_artist_query="",
            dataset_label="500 bài nhạc mẫu",
        )
        return problem

    # ── Running ─────────────────────────────────────────────────────────
    def _sync_run_button(self) -> None:
        if self.is_running():
            self._run_btn.setText("Dừng thực nghiệm")
            self._run_btn.set_glyph("stop")
            self._run_btn.set_tone("warning")
        else:
            self._run_btn.setText("Chạy thực nghiệm")
            self._run_btn.set_glyph("play")
            self._run_btn.set_tone("lime")
        self._run_btn.updateGeometry()

    @Slot()
    def trigger_run_or_cancel(self) -> None:
        if self.is_running():
            self._cancel_event.set()
            self._status_label.setText("Đang dừng sau lượt hiện tại…")
            self.state_changed.emit()
            return

        try:
            problem = self._build_problem_instance()
        except Exception as exc:
            self._status_label.setText(f"Không tạo được bài toán: {exc}")
            return

        self._cancel_event = Event()
        self._config_group.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._progress_bar.set_progress(0.02, animate=False)
        self._progress_bar.set_running(True)
        self._status_label.setText("0%")

        for vessel_card in self._cards.values():
            vessel_card.show_busy("Chờ", "", 0.0, active=False)
        self._speed_card.show_busy("Đang đo…", "", 0.15, active=True)
        self._chart.set_loading(True)

        thread = QThread(self)
        worker = _BenchmarkWorker(
            problem=problem,
            sa_config=self._sa_cfg,
            beam_config=self._beam_cfg,
            firefly_config=self._fa_cfg,
            num_runs=self._selected_runs,
            base_seed=self._seed_spin.value(),
            cancel_event=self._cancel_event,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.completed.connect(self._on_worker_completed)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)

        self._thread = thread
        self._worker = worker
        self._sync_run_button()
        self.state_changed.emit()
        thread.start()

    @Slot(int, int, str)
    def _on_worker_progress(self, done: int, total: int, message: str) -> None:
        frac = done / max(1, total)
        self._progress_bar.set_progress(frac, animate=True, duration=160)
        pct = int(round(frac * 100))

        match = _PROGRESS_RE.match(message)
        if match is None:
            self._status_label.setText(f"{pct}%")
            return

        phase, algo_key, run_text, runs_text = match.groups()
        run, runs = int(run_text), int(runs_text)
        self._status_label.setText(
            f"{pct}% · {T.algo_short(algo_key)} ({run}/{runs})"
        )
        vessel_card = self._cards.get(algo_key)
        if vessel_card is None:
            return
        if phase == "Running":
            vessel_card.show_busy(
                f"Lượt {run}/{runs}", "Đang giải…", (run - 1) / runs, active=True
            )
        else:
            vessel_card.show_busy(
                f"{run}/{runs} lượt", "", run / runs, active=False
            )

    @Slot(object)
    def _on_worker_completed(self, suite: BenchmarkSuiteResult) -> None:
        if not suite.summaries:
            self._refresh_summary_card()
            self._status_label.setText("Đã hủy")
            return

        self._last_suite = suite
        self._progress_bar.complete_with_pulse()
        self._export_btn.setEnabled(True)

        seconds = suite.total_elapsed_ms / 1000.0
        self._status_label.setText(
            f"Đã dừng · {seconds:.2f}s"
            if self._cancel_event.is_set()
            else f"{seconds:.2f} giây"
        )

        ranked = sorted(suite.summaries, key=lambda s: s.mean_value, reverse=True)
        fastest = min(suite.summaries, key=lambda s: s.avg_runtime_ms)

        rank_levels = {
            s.algorithm: lvl
            for s, lvl in zip(ranked, (0.84, 0.56, 0.38))
        }
        by_key = {summary.algorithm: summary for summary in suite.summaries}
        specs = self._standby_specs()
        for algo in T.ALGOS:
            summary = by_key.get(algo.key)
            vessel_card = self._cards[algo.key]
            if summary is None:
                headline, meta = specs[algo.key]
                vessel_card.show_standby(headline, meta, "")
                continue
            vessel_card.show_result(
                summary.best_value,
                formatter=lambda v: f"{v:,.1f}",
                meta=f"TB {summary.mean_value:,.1f} ± {summary.std_dev:,.1f}",
                detail=f"{summary.avg_runtime_ms:,.1f} ms",
                fill=rank_levels.get(algo.key, 0.52),
                winner=summary.is_winner,
            )

        most_stable = min(suite.summaries, key=lambda s: s.std_dev)
        self._speed_card.show_result(
            fastest.avg_runtime_ms,
            formatter=lambda v: f"{v:,.1f} ms",
            meta=f"Nhanh nhất: {T.algo_short(fastest.algorithm)}",
            detail=f"Độ lệch thấp nhất: ±{most_stable.std_dev:,.1f}",
            fill=0.68,
            winner=False,
        )

        self._chart.set_histories(
            {s.algorithm: s.mean_convergence for s in suite.summaries},
            animate_reveal=True,
        )
        self._populate_table(suite)

    def _populate_table(self, suite: BenchmarkSuiteResult) -> None:
        self._table.setRowCount(len(suite.summaries))
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

        winner_row = -1
        for row, summary in enumerate(suite.summaries):
            self._table.setRowHeight(row, 40)
            if summary.is_winner:
                winner_row = row
            bold = summary.is_winner
            algo = T.ALGO_BY_KEY.get(summary.algorithm)

            name = QTableWidgetItem(summary.algorithm)
            name.setFont(
                make_ui_font(13, QFont.Weight.Bold if bold else QFont.Weight.DemiBold)
            )
            if algo is not None:
                name.setData(Qt.ItemDataRole.UserRole, algo.color)
            self._table.setItem(row, 0, name)

            values = [
                f"{summary.best_value:,.1f}",
                f"{summary.mean_value:,.1f}",
                f"{summary.worst_value:,.1f}",
                f"± {summary.std_dev:,.1f}",
                f"{summary.mean_utilization_pct:.2f}%",
                f"{summary.avg_runtime_ms:,.1f} ms",
            ]
            for col, text in enumerate(values, start=1):
                item = QTableWidgetItem(text)
                item.setTextAlignment(right)
                item.setFont(make_table_mono_font(12, bold=bold))
                self._table.setItem(row, col, item)

        self._table.animate_winner_row(winner_row)

    @Slot(str)
    def _on_worker_failed(self, error_message: str) -> None:
        self._refresh_summary_card()
        self._status_label.setText(f"Lượt chạy gặp lỗi: {error_message}")

    @Slot()
    def _on_thread_finished(self) -> None:
        self._config_group.setEnabled(True)
        self._progress_bar.set_running(False)
        self._chart.set_loading(False)
        self._thread = None
        self._worker = None
        self._sync_run_button()
        self._export_btn.setEnabled(self._last_suite is not None)
        self.state_changed.emit()

    @Slot()
    def export_results(self) -> None:
        if self._last_suite is None:
            return
        default_name = f"knapsack_benchmark_N{self._last_suite.item_count}.csv"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất kết quả đối sánh (CSV)",
            default_name,
            "CSV Files (*.csv)",
        )
        if not file_path:
            return
        try:
            saved = export_benchmark_results_csv(file_path, self._last_suite)
            self._status_label.setText(f"Đã lưu {saved.name}")
            self.toast_requested.emit(f"Đã xuất kết quả ra {saved.name}", "accent")
        except Exception:
            self._status_label.setText("Không thể ghi tệp CSV")
            self.toast_requested.emit("Không thể ghi tệp CSV", "warning")

    def shutdown_workers(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._cancel_event.set()
            self._thread.quit()
            self._thread.wait(3000)

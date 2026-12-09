from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedLayout,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.exact_oracle import ExactOracleResult, solve_exact_oracle
from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import OptimizationResult
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.sa_local_beam import SALocalBeamConfig, solve_sa_local_beam
from core.simulated_annealing import (
    SimulatedAnnealingConfig,
    solve_simulated_annealing,
)
from services.csv_service import (
    ARTIST_BOOST_POINTS,
    TrackRecord,
    build_spotify_knapsack,
    export_episodes_csv,
    export_tracklist_csv,
    extract_track_year,
    format_duration_long,
    format_duration_mmss,
    load_tracks_from_csv,
    playlist_year_bounds,
)
from services.spotify_optimizer import (
    DisjointSeriesResult,
    ParetoSuiteResult,
    solve_max_disjoint_episodes,
    solve_pareto_knapsack,
)
from services.spotify_service import (
    SpotifyConfigError,
    SpotifyServiceError,
    create_spotify_playlist,
    create_spotify_playlist_series,
    fetch_playlist_tracks,
    is_spotify_configured,
)
from ui import theme as T
from ui.animations import (
    AnimatedProgressBar,
    BentoTableWidget,
    InvertingPillButton,
    create_minimal_icon,
    make_table_mono_font,
    make_ui_font,
)
from ui.liquid import AlgoVesselCard, LiquidSegmented
from ui.widgets.chrome import StudioDialog, card, label
from ui.widgets.elided_label import ElidedLabel
from ui.widgets.spotify_modes import ParetoFrontierBanner, ResponsiveEpisodeBanner
from ui.widgets.spotify_setup import SpotifySetupDialog

SAMPLE_CSV_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "sample_500_tracks.csv"
)

_STANDBY_SPECS: dict[str, tuple[str, str]] = {
    "SA + Local Beam": ("Chùm k = 8 · T₀ 800", "180 thế hệ lai"),
    "Binary Firefly Algorithm": ("Quần thể 20 · β₀ 1", "110 thế hệ"),
    "Simulated Annealing": ("T₀ 1000 · α 0.992", "800 vòng lặp"),
    "Local Beam Search": ("Chùm k = 8", "200 thế hệ"),
}


class _FetchPlaylistWorker(QObject):
    progress = Signal(int, int)
    completed = Signal(str, list)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, playlist_url: str, cancel_event: Event) -> None:
        super().__init__()
        self._playlist_url = playlist_url
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            title, tracks = fetch_playlist_tracks(
                self._playlist_url,
                progress_callback=lambda fetched, total: self.progress.emit(
                    fetched, total
                ),
                cancel_event=self._cancel_event,
            )
            self.completed.emit(title, tracks)
        except (SpotifyConfigError, SpotifyServiceError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Lỗi Spotify API: {exc}")
        finally:
            self.finished.emit()


class _TimeBoxWorker(QObject):
    progress = Signal(int, int, str)
    completed = Signal(str, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        opt_mode: str,
        tracks: list[TrackRecord],
        target_minutes: int,
        popularity_weight: float,
        recency_weight: float,
        target_year: int | None,
        boost_artist: str,
        dataset_label: str,
        diversity_mode: str,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._opt_mode = opt_mode
        self._tracks = tracks
        self._target_minutes = target_minutes
        self._popularity_weight = popularity_weight
        self._recency_weight = recency_weight
        self._target_year = target_year
        self._boost_artist = boost_artist
        self._dataset_label = dataset_label
        self._diversity_mode = diversity_mode
        self._cancel_event = cancel_event

    def _diversity_params(self) -> tuple[float, int | None]:
        if self._diversity_mode == "submodular":
            return 0.72, None
        if self._diversity_mode == "cap2":
            return 0.85, 2
        return 1.0, None

    @Slot()
    def run(self) -> None:
        try:
            decay, max_per_artist = self._diversity_params()
            if self._opt_mode == "pareto":
                suite = solve_pareto_knapsack(
                    tracks=self._tracks,
                    target_minutes=self._target_minutes,
                    popularity_weight=self._popularity_weight,
                    recency_weight=self._recency_weight,
                    target_year=self._target_year,
                    boost_artist_query=self._boost_artist,
                    dataset_label=self._dataset_label,
                    artist_diversity_decay=decay,
                    max_tracks_per_artist=max_per_artist,
                    progress_callback=lambda d, tot, nm: self.progress.emit(
                        d, tot, nm
                    ),
                    cancel_event=self._cancel_event,
                )
                self.completed.emit("pareto", suite)
                return

            # Deduplicate identical URIs so single/series never repeats the same track
            seen: set[str] = set()
            unique_tracks: list[TrackRecord] = []
            for tr in self._tracks:
                if tr.track_uri not in seen:
                    seen.add(tr.track_uri)
                    unique_tracks.append(tr)

            use_div = self._opt_mode != "series"
            problem, scores_by_uri, boosted_uris = build_spotify_knapsack(
                tracks=unique_tracks,
                target_minutes=self._target_minutes,
                popularity_weight=self._popularity_weight,
                recency_weight=self._recency_weight,
                prefer_newer=True,
                boost_artist_query=self._boost_artist,
                dataset_label=self._dataset_label,
                target_year=self._target_year,
                artist_diversity_decay=decay if use_div else 1.0,
                max_tracks_per_artist=max_per_artist if use_div else None,
            )

            if self._opt_mode == "series":
                series_map = solve_max_disjoint_episodes(
                    tracks=unique_tracks,
                    base_problem=problem,
                    progress_callback=lambda d, tot, nm: self.progress.emit(
                        d, tot, nm
                    ),
                    cancel_event=self._cancel_event,
                )
                self.completed.emit(
                    "series",
                    (unique_tracks, series_map, scores_by_uri, boosted_uris, problem.capacity),
                )
                return

            # Classic single-playlist mode (scales cleanly from <10 to >3,000 tracks)
            n_items = max(1, problem.n)
            div = max(1.0, (n_items / 650.0) ** 0.5)
            hyb_iters = max(45, int(round(180 / div)))
            sa_iters = max(240, int(round(800 / div)))
            beam_iters = max(45, int(round(200 / div)))
            fa_iters = max(28, int(round(110 / div)))
            fa_pop = 20 if n_items <= 900 else 12

            results: dict[str, OptimizationResult] = {}
            steps = [
                (
                    "SA + Local Beam",
                    lambda: solve_sa_local_beam(
                        problem,
                        SALocalBeamConfig(
                            beam_width=8 if n_items <= 1200 else 5,
                            max_iterations=hyb_iters,
                            initial_temp=800.0,
                            cooling_rate=0.982,
                            sa_steps_per_beam=4,
                            stagnation_limit=14,
                            seed=42,
                        ),
                        cancel_event=self._cancel_event,
                    ),
                ),
                (
                    "Binary Firefly Algorithm",
                    lambda: solve_binary_firefly(
                        problem,
                        FireflyConfig(
                            population_size=fa_pop,
                            max_iterations=fa_iters,
                            beta0=1.0,
                            gamma=0.5,
                            alpha=0.25,
                            seed=42,
                        ),
                        cancel_event=self._cancel_event,
                    ),
                ),
                (
                    "Simulated Annealing",
                    lambda: solve_simulated_annealing(
                        problem,
                        SimulatedAnnealingConfig(
                            initial_temp=1000.0,
                            cooling_rate=0.992,
                            max_iterations=sa_iters,
                            seed=42,
                        ),
                        cancel_event=self._cancel_event,
                    ),
                ),
                (
                    "Local Beam Search",
                    lambda: solve_local_beam(
                        problem,
                        LocalBeamConfig(
                            beam_width=8 if n_items <= 1200 else 5,
                            max_iterations=beam_iters,
                            stagnation_limit=15,
                            seed=42,
                        ),
                        cancel_event=self._cancel_event,
                    ),
                ),
            ]

            for idx, (algo_name, runner) in enumerate(steps):
                if self._cancel_event.is_set():
                    break
                self.progress.emit(idx, len(steps), algo_name)
                results[algo_name] = runner()
                self.progress.emit(idx + 1, len(steps), algo_name)

            oracle = solve_exact_oracle(problem)
            self.completed.emit(
                "single",
                (
                    unique_tracks,
                    results,
                    scores_by_uri,
                    boosted_uris,
                    problem.capacity,
                    oracle,
                ),
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class _CreatePlaylistWorker(QObject):
    progress = Signal(int, int)
    completed = Signal(list)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        episodes_payload: list[tuple[str, str, list[str]]],
        public: bool,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._episodes_payload = episodes_payload
        self._public = public
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            if len(self._episodes_payload) == 1:
                name, desc, uris = self._episodes_payload[0]
                url = create_spotify_playlist(
                    name=name,
                    description=desc,
                    track_uris=uris,
                    public=self._public,
                    cancel_event=self._cancel_event,
                )
                self.completed.emit([url])
            else:
                urls = create_spotify_playlist_series(
                    episodes=self._episodes_payload,
                    public=self._public,
                    progress_callback=lambda d, tot: self.progress.emit(d, tot),
                    cancel_event=self._cancel_event,
                )
                self.completed.emit(urls)
        except (SpotifyConfigError, SpotifyServiceError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Không thể tạo playlist: {exc}")
        finally:
            self.finished.emit()


class _CreatePlaylistDialog(StudioDialog):
    def __init__(
        self,
        default_title: str,
        total_episodes: int = 1,
        active_episode_num: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Lưu lên Spotify",
            "",
            width=440,
            parent=parent,
        )
        self._total_episodes = max(1, total_episodes)

        name_label = label("Tên danh sách nhạc", "FieldLabel", self)
        self.body.addWidget(name_label)
        self._title_edit = QLineEdit(default_title, self)
        self._title_edit.setObjectName("Input")
        name_label.setBuddy(self._title_edit)
        self.body.addWidget(self._title_edit)

        self._batch_check: QCheckBox | None = None
        self._from_spin: QSpinBox | None = None
        self._to_spin: QSpinBox | None = None

        if self._total_episodes > 1:
            self._batch_check = QCheckBox(
                f"Lưu nhiều phần liên tiếp lên Spotify (hiện có {self._total_episodes} phần)",
                self,
            )
            self._batch_check.setChecked(False)
            self.body.addWidget(self._batch_check)

            range_wrap = QWidget(self)
            range_row = QHBoxLayout(range_wrap)
            range_row.setContentsMargins(0, 0, 0, 0)
            range_row.setSpacing(8)
            range_row.addWidget(label("Từ phần", "Muted", range_wrap))

            self._from_spin = QSpinBox(range_wrap)
            self._from_spin.setRange(1, self._total_episodes)
            self._from_spin.setValue(1)
            range_row.addWidget(self._from_spin)

            range_row.addWidget(label("đến phần", "Muted", range_wrap))
            self._to_spin = QSpinBox(range_wrap)
            self._to_spin.setRange(1, self._total_episodes)
            self._to_spin.setValue(min(5, self._total_episodes))
            range_row.addWidget(self._to_spin)
            range_row.addStretch(1)
            range_wrap.setVisible(False)
            self.body.addWidget(range_wrap)

            self._batch_check.toggled.connect(range_wrap.setVisible)

        self._public_check = QCheckBox("Công khai playlist", self)
        self._public_check.setChecked(False)
        self.body.addWidget(self._public_check)

        cancel_btn = InvertingPillButton(
            "Hủy", tone="dark_outline", pill_height=34, parent=self
        )
        cancel_btn.clicked.connect(self.reject)
        self.footer.addWidget(cancel_btn)

        ok_btn = InvertingPillButton(
            "Tạo playlist", tone="lime", pill_height=34, parent=self
        )
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        self.footer.addWidget(ok_btn)
        self._title_edit.setFocus()
        self._title_edit.selectAll()

    @property
    def playlist_title(self) -> str:
        return self._title_edit.text().strip()

    @property
    def is_public(self) -> bool:
        return self._public_check.isChecked()

    @property
    def is_batch_series(self) -> bool:
        return self._batch_check is not None and self._batch_check.isChecked()

    @property
    def episode_range(self) -> tuple[int, int]:
        if self._from_spin is None or self._to_spin is None:
            return (1, 1)
        a = self._from_spin.value()
        b = self._to_spin.value()
        return (min(a, b), max(a, b))


class SpotifyTab(QWidget):
    state_changed = Signal()
    toast_requested = Signal(str, str)
    shutdown_ready = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = T.PALETTES[1]
        T.bind_widget_palette(self, 1)
        self.setStyleSheet(T.get_stylesheet(1))

        self._tracks: list[TrackRecord] = []
        self._opt_tracks: list[TrackRecord] = []
        self._source_name: str = ""
        self._opt_mode: str = "single"  # "single" | "pareto" | "series"

        # State for Single & Pareto modes
        self._results: dict[str, OptimizationResult] = {}
        self._single_oracle: ExactOracleResult | None = None
        self._diversity_mode: str = "linear"
        self._scores_by_uri: dict[str, float] = {}
        self._boosted_uris: set[str] = set()
        self._pareto_suite: ParetoSuiteResult | None = None
        self._active_pareto_idx: int = 2

        # State for Disjoint Multi-Episode Series mode
        self._series_results: dict[str, DisjointSeriesResult] = {}
        self._active_episode_idx: int = 0

        self._active_algorithm: str = ""
        self._selected_tracks: list[TrackRecord] = []
        self._min_year: int = 2020
        self._max_year: int = 2026
        self._has_valid_years: bool = True

        self._initial_sample_pending = True
        self._shutdown_requested = False
        self._search_query = ""

        self._active_thread: QThread | None = None
        self._active_worker: QObject | None = None
        self._busy_mode: str = ""
        self._cancel_event = Event()
        self._algo_cards: dict[str, AlgoVesselCard] = {}

        self._build_ui()
        QShortcut(QKeySequence("Esc"), self).activated.connect(self._handle_escape)

    @property
    def loaded_tracks(self) -> list[TrackRecord]:
        return self._tracks

    @property
    def loaded_source_name(self) -> str:
        return self._source_name

    @Slot()
    def focus_search_box(self) -> None:
        self._search_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._search_input.selectAll()

    @Slot()
    def _handle_escape(self) -> None:
        if self._search_input.hasFocus() and self._search_input.text():
            self._search_input.clear()
            return
        self.cancel_active_task()

    def is_busy(self) -> bool:
        return self._active_thread is not None

    def _has_any_result(self) -> bool:
        if self._opt_mode == "series":
            return bool(self._series_results)
        return bool(self._results)

    def can_export(self) -> bool:
        return bool(self._selected_tracks) and not self.is_busy()

    def can_create_playlist(self) -> bool:
        return bool(self._selected_tracks) and not self.is_busy()

    def can_optimize(self) -> bool:
        return bool(self._tracks) and not self.is_busy()

    def connection_summary(self) -> str:
        return (
            "Đã kết nối Spotify"
            if is_spotify_configured()
            else "Ngoại tuyến · dùng tệp CSV"
        )

    def refresh_theme(self) -> None:
        return

    @Slot()
    def ensure_initial_dataset(self) -> None:
        if self._initial_sample_pending:
            self._initial_sample_pending = False
            if not self._tracks:
                self._load_sample_dataset()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.ensure_initial_dataset()

    # ── Layout (Dashboard V14 Hero Card + Asymmetric Bento Grid) ────────
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 2, 18, 18)
        root.setSpacing(12)

        head_wrap = QWidget(self)
        head_wrap.setFixedHeight(34)
        head_row = QHBoxLayout(head_wrap)
        head_row.setContentsMargins(4, 0, 2, 0)
        head_row.setSpacing(12)
        head_row.addWidget(label("Spotify Time-Boxer", "PageTitle", head_wrap))
        head_row.addStretch(1)

        self._opt_mode_chips = LiquidSegmented(
            items=[
                ("Một danh sách", "single"),
                ("Chọn gu nhạc", "pareto"),
                ("Chia nhiều phần", "series"),
            ],
            initial_value="single",
            expanding=False,
            chip_height=25,
            parent=head_wrap,
        )
        self._opt_mode_chips.selection_changed.connect(self._on_opt_mode_changed)
        head_row.addWidget(self._opt_mode_chips)
        root.addWidget(head_wrap)

        # Row 1: Hero Time-Box Bento Card (left) + Priority & Year Card (right)
        top_bento = QHBoxLayout()
        top_bento.setSpacing(13)
        top_bento.addWidget(self._build_hero_timebox_card(), 6)
        top_bento.addWidget(self._build_priority_card(), 5)
        root.addLayout(top_bento)

        # Row 2: 2x2 Interactive Algorithm Switcher Quad (left) + Wide Tracklist Bento Card (right)
        bottom_bento = QHBoxLayout()
        bottom_bento.setSpacing(13)

        algo_grid = QGridLayout()
        algo_grid.setContentsMargins(0, 0, 0, 0)
        algo_grid.setHorizontalSpacing(10)
        algo_grid.setVerticalSpacing(10)
        quad_positions = ((0, 0), (0, 1), (1, 0), (1, 1))
        for (r, c), algo in zip(quad_positions, T.ALGOS):
            vessel_card = AlgoVesselCard(
                algo, interactive=True, compact=True, parent=self
            )
            vessel_card.setFixedWidth(168)
            vessel_card.setToolTip("Bấm để xem kết quả của thuật toán này")
            vessel_card.clicked.connect(
                lambda checked=False, name=algo.key: self._select_algorithm_view(name)
            )
            self._algo_cards[algo.key] = vessel_card
            algo_grid.addWidget(vessel_card, r, c)
        algo_grid.setRowStretch(0, 1)
        algo_grid.setRowStretch(1, 1)
        bottom_bento.addLayout(algo_grid, 0)

        bottom_bento.addWidget(self._build_tracklist_card(), 1)
        root.addLayout(bottom_bento, 1)

        self._update_connection_caption()
        self._show_solver_standby()

    def _build_hero_timebox_card(self) -> QFrame:
        hero = QFrame(self)
        hero.setObjectName("HeroCard")
        hero.setFixedHeight(220)
        lay = QVBoxLayout(hero)
        lay.setContentsMargins(20, 15, 20, 15)
        lay.setSpacing(8)

        # Top row inside Hero Card: Dynamic track count & duration badge + Quick source pills
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self._hero_title = ElidedLabel("Chưa có bài nào", hero)
        self._hero_title.setFont(make_ui_font(13, QFont.Weight.Bold))
        self._hero_title.setStyleSheet(f"color: {self._pal.accent_text};")
        top_row.addWidget(self._hero_title, 1)

        self._sample_btn = InvertingPillButton(
            "Kho mẫu", tone="dark_outline", pill_height=26, parent=hero
        )
        self._sample_btn.setToolTip("Nạp kho nhạc mẫu đi kèm ứng dụng")
        self._sample_btn.clicked.connect(self._load_sample_dataset)
        top_row.addWidget(self._sample_btn)

        self._import_btn = InvertingPillButton(
            "Mở CSV",
            tone="dark_outline",
            pill_height=26,
            icon_name="folder",
            parent=hero,
        )
        self._import_btn.setToolTip("Mở tệp CSV bất kỳ số lượng bài từ Exportify")
        self._import_btn.clicked.connect(self._import_local_csv)
        top_row.addWidget(self._import_btn)

        self._setup_btn = InvertingPillButton(
            "Kết nối",
            tone="ghost",
            pill_height=26,
            icon_name="link",
            parent=hero,
        )
        self._setup_btn.clicked.connect(self._open_spotify_setup)
        top_row.addWidget(self._setup_btn)
        lay.addLayout(top_row)

        # Middle row: Big editorial Duration Readout + Preset pills
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)
        self._budget_badge = QLabel("60 phút", hero)
        self._budget_badge.setFont(make_ui_font(30, QFont.Weight.Bold))
        self._budget_badge.setStyleSheet(
            f"color: {self._pal.text}; background: transparent;"
        )
        mid_row.addWidget(self._budget_badge)

        slider_col = QVBoxLayout()
        slider_col.setSpacing(4)
        self._budget_slider = QSlider(Qt.Orientation.Horizontal, hero)
        self._budget_slider.setRange(5, 240)
        self._budget_slider.setValue(60)
        self._budget_slider.setAccessibleName("Thời lượng playlist tính bằng phút")
        self._budget_slider.valueChanged.connect(self._on_budget_slider_changed)
        slider_col.addWidget(self._budget_slider)

        self._preset_chips = LiquidSegmented(
            items=[("30p", 30), ("45p", 45), ("60p", 60), ("90p", 90)],
            initial_value=60,
            expanding=True,
            chip_height=24,
            parent=hero,
        )
        self._preset_chips.selection_changed.connect(self._select_budget_preset)
        slider_col.addWidget(self._preset_chips)
        mid_row.addLayout(slider_col, 1)
        lay.addLayout(mid_row)

        self._progress_bar = AnimatedProgressBar(height=4, parent=hero)
        lay.addWidget(self._progress_bar)

        # Bottom row: Primary CTA pill + Spotify playlist URL fetch bar
        bot_row = QHBoxLayout()
        bot_row.setSpacing(8)
        self._optimize_btn = InvertingPillButton(
            "Xếp playlist 60 phút",
            tone="lime",
            pill_height=36,
            icon_name="play",
            parent=hero,
        )
        self._optimize_btn.setEnabled(False)
        self._optimize_btn.clicked.connect(self.run_optimization)
        bot_row.addWidget(self._optimize_btn)

        self._url_input = QLineEdit(hero)
        self._url_input.setObjectName("Input")
        self._url_input.setPlaceholderText("Dán liên kết playlist Spotify…")
        self._url_input.setAccessibleName("Liên kết playlist Spotify")
        self._url_input.setClearButtonEnabled(True)
        self._url_input.textChanged.connect(self._on_url_input_changed)
        self._url_input.returnPressed.connect(self._fetch_spotify_playlist)
        bot_row.addWidget(self._url_input, 1)

        self._paste_btn = InvertingPillButton(
            "Dán", tone="ghost", pill_height=34, parent=hero
        )
        self._paste_btn.setToolTip("Dán nhanh liên kết từ bộ nhớ tạm (Clipboard)")
        self._paste_btn.clicked.connect(self._paste_playlist_url)
        bot_row.addWidget(self._paste_btn)

        self._fetch_btn = InvertingPillButton(
            "Tải", tone="dark_outline", pill_height=34, parent=hero
        )
        self._fetch_btn.setToolTip("Tải toàn bộ bài hát từ playlist Spotify")
        self._fetch_btn.clicked.connect(self._fetch_spotify_playlist)
        bot_row.addWidget(self._fetch_btn)
        lay.addLayout(bot_row)

        self._status_lbl = ElidedLabel("", hero)
        self._status_lbl.setObjectName("Muted")
        self._status_lbl.setVisible(False)
        lay.addWidget(self._status_lbl)
        return hero

    def _build_priority_card(self) -> QFrame:
        pcard = card(self)
        pcard.setFixedHeight(220)
        vbox = QVBoxLayout(pcard)
        vbox.setContentsMargins(18, 13, 18, 13)
        vbox.setSpacing(6)

        head = QHBoxLayout()
        head.addWidget(label("Gu nhạc ưu tiên", "CardTitle", pcard), 1)
        self._year_jump_chips = LiquidSegmented(
            items=[("Nhạc mới (2026)", "newest"), ("Nhạc cũ (2020)", "oldest")],
            initial_value="newest",
            expanding=False,
            chip_height=23,
            parent=pcard,
        )
        self._year_jump_chips.selection_changed.connect(self._on_year_jump_clicked)
        head.addWidget(self._year_jump_chips)
        vbox.addLayout(head)

        # Row 1: Balance slider between Popularity vs Release Year
        pop_head = QHBoxLayout()
        pop_head.addWidget(label("Độ nổi tiếng & Năm ra mắt", "FieldLabel", pcard), 1)
        self._pop_val = QLabel("Bài nổi 65% · Năm 35%", pcard)
        self._pop_val.setFont(make_table_mono_font(11.5, bold=True))
        self._pop_val.setStyleSheet(f"color: {self._pal.text};")
        pop_head.addWidget(self._pop_val)
        vbox.addLayout(pop_head)

        self._pop_slider = QSlider(Qt.Orientation.Horizontal, pcard)
        self._pop_slider.setRange(0, 100)
        self._pop_slider.setValue(65)
        self._pop_slider.setAccessibleName("Mức ưu tiên bài nổi tiếng và năm ra mắt")
        self._pop_slider.valueChanged.connect(self._on_pop_balance_changed)
        vbox.addWidget(self._pop_slider)

        # Row 2: Dynamic Release Year Slider directly bound to loaded playlist years!
        yr_head = QHBoxLayout()
        self._year_range_lbl = label("Năm ra mắt (2020 – 2026)", "FieldLabel", pcard)
        yr_head.addWidget(self._year_range_lbl, 1)
        self._year_val = QLabel("Quanh năm 2026", pcard)
        self._year_val.setFont(make_table_mono_font(11.5, bold=True))
        self._year_val.setStyleSheet(f"color: {self._pal.accent_text};")
        yr_head.addWidget(self._year_val)
        vbox.addLayout(yr_head)

        self._year_slider = QSlider(Qt.Orientation.Horizontal, pcard)
        self._year_slider.setRange(2020, 2026)
        self._year_slider.setSingleStep(1)
        self._year_slider.setPageStep(1)
        self._year_slider.setValue(2026)
        self._year_slider.setAccessibleName("Năm ra mắt trong playlist")
        self._year_slider.valueChanged.connect(self._on_year_slider_changed)
        vbox.addWidget(self._year_slider)

        # Row 3: Two-column grid: Favorite artist boost (left) + Non-linear Artist Diversity (right)
        bot_grid = QGridLayout()
        bot_grid.setContentsMargins(0, 1, 0, 0)
        bot_grid.setHorizontalSpacing(10)
        bot_grid.setVerticalSpacing(3)

        boost_head = QHBoxLayout()
        boost_head.setContentsMargins(0, 0, 0, 0)
        boost_label = label("Ca sĩ yêu thích", "FieldLabel", pcard)
        boost_head.addWidget(boost_label, 1)
        self._boost_badge = label("", "Faint", pcard)
        boost_head.addWidget(self._boost_badge)
        bot_grid.addLayout(boost_head, 0, 0)

        div_label = label("Đa dạng ca sĩ (Phi tuyến)", "FieldLabel", pcard)
        bot_grid.addWidget(div_label, 0, 1)

        self._boost_input = QLineEdit(pcard)
        self._boost_input.setObjectName("Input")
        self._boost_input.setFixedHeight(30)
        self._boost_input.setPlaceholderText("Daft Punk, The Weeknd")
        self._boost_input.setToolTip("Nhập nhiều nghệ sĩ, cách nhau bằng dấu phẩy")
        boost_label.setBuddy(self._boost_input)
        self._boost_input.textChanged.connect(self._update_boost_match_preview)
        bot_grid.addWidget(self._boost_input, 1, 0)

        self._diversity_chips = LiquidSegmented(
            items=[
                ("Tuyến tính", "linear"),
                ("Giảm biên", "submodular"),
                ("Tối đa 2", "cap2"),
            ],
            initial_value="linear",
            expanding=True,
            chip_height=30,
            parent=pcard,
        )
        self._diversity_chips.setToolTip(
            "Tuyến tính: Knapsack chuẩn (giải được Exact DP) · "
            "Giảm biên: v·0.72^(r-1) theo ca sĩ (hàm Submodular phá vỡ Bellman DP) · "
            "Tối đa 2: trần ≤ 2 bài/ca sĩ kèm giảm biên"
        )
        self._diversity_chips.selection_changed.connect(self._on_diversity_mode_changed)
        bot_grid.addWidget(self._diversity_chips, 1, 1)
        bot_grid.setColumnStretch(0, 5)
        bot_grid.setColumnStretch(1, 6)
        vbox.addLayout(bot_grid)
        return pcard

    def _build_search_field(self, parent: QWidget) -> QFrame:
        field = QFrame(parent)
        field.setObjectName("SearchField")

        row = QHBoxLayout(field)
        row.setContentsMargins(10, 0, 6, 0)
        row.setSpacing(6)

        icon = QLabel(field)
        icon.setPixmap(
            create_minimal_icon("search", self._pal.muted, 14).pixmap(14, 14)
        )
        self._search_icon_lbl = icon
        row.addWidget(icon)

        self._search_input = QLineEdit(field)
        self._search_input.setObjectName("SearchInput")
        self._search_input.setPlaceholderText("Tìm bài, nghệ sĩ, album")
        self._search_input.setAccessibleName("Lọc danh sách bài hát")
        self._search_input.textChanged.connect(self._on_search_changed)
        row.addWidget(self._search_input, 1)

        self._clear_search_btn = InvertingPillButton(
            "", tone="ghost", pill_height=22, icon_name="close", parent=field
        )
        self._clear_search_btn.setAccessibleName("Xóa từ khóa")
        self._clear_search_btn.setToolTip("Xóa từ khóa")
        self._clear_search_btn.setVisible(False)
        self._clear_search_btn.clicked.connect(self._search_input.clear)
        row.addWidget(self._clear_search_btn)

        self._count_pill = label("0 bài", "CountChip", field)
        row.addWidget(self._count_pill)
        return field

    def _build_tracklist_card(self) -> QFrame:
        frame = card(self)
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(18, 14, 18, 10)
        vbox.setSpacing(9)

        header = QHBoxLayout()
        header.setSpacing(8)

        self._tracklist_title = ElidedLabel("Kho nhạc", frame)
        self._tracklist_title.setObjectName("CardTitle")
        header.addWidget(self._tracklist_title, 1)

        search = self._build_search_field(frame)
        search.setMinimumWidth(220)
        search.setMaximumWidth(320)
        header.addWidget(search, 1)

        self._export_csv_btn = InvertingPillButton(
            "Xuất CSV",
            tone="dark_outline",
            pill_height=30,
            icon_name="export",
            parent=frame,
        )
        self._export_csv_btn.setEnabled(False)
        self._export_csv_btn.clicked.connect(self.export_tracklist)
        header.addWidget(self._export_csv_btn)

        self._save_spotify_btn = InvertingPillButton(
            "Lưu lên Spotify",
            tone="dark",
            pill_height=30,
            icon_name="playlist",
            parent=frame,
        )
        self._save_spotify_btn.setEnabled(False)
        self._save_spotify_btn.clicked.connect(self.prompt_create_playlist)
        header.addWidget(self._save_spotify_btn)
        vbox.addLayout(header)

        # Collapsible responsive mode banners (Pareto Frontier & Multi-Episode Series)
        self._pareto_banner = ParetoFrontierBanner(frame)
        self._pareto_banner.setVisible(False)
        self._pareto_banner.point_selected.connect(self._on_pareto_point_selected)
        vbox.addWidget(self._pareto_banner)

        self._episode_banner = ResponsiveEpisodeBanner(frame)
        self._episode_banner.setVisible(False)
        self._episode_banner.episode_selected.connect(self._on_episode_selected)
        self._episode_banner.export_series_requested.connect(self.export_all_episodes_csv)
        vbox.addWidget(self._episode_banner)

        self._table = BentoTableWidget(0, 6, parent=frame)
        self._table.setHorizontalHeaderLabels(
            ["#", "Bài hát", "Nghệ sĩ", "Năm", "Thời lượng", "Phổ biến"]
        )
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.verticalHeader().setVisible(False)
        self._table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._table.setShowGrid(False)

        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(0, 50)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for col in (0, 1, 2):
            self._table.horizontalHeaderItem(col).setTextAlignment(left)
        for col, col_w in ((3, 66), (4, 88), (5, 96)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self._table.setColumnWidth(col, col_w)
            self._table.horizontalHeaderItem(col).setTextAlignment(right)
        hdr.setMinimumSectionSize(50)

        self._tracklist_stack = QStackedLayout()
        self._tracklist_empty = label("Chưa có dữ liệu.", "Muted", frame)
        self._tracklist_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tracklist_empty.setWordWrap(True)
        self._tracklist_stack.addWidget(self._tracklist_empty)
        self._tracklist_stack.addWidget(self._table)
        vbox.addLayout(self._tracklist_stack, 1)
        return frame

    # ── Small state helpers ─────────────────────────────────────────────
    def _cta_text_for_mode(self, minutes: int) -> str:
        if self._opt_mode == "pareto":
            return f"Gợi ý theo gu {minutes} phút"
        if self._opt_mode == "series":
            return f"Chia nhiều phần {minutes} phút"
        return f"Xếp playlist {minutes} phút"

    def _on_opt_mode_changed(self, mode: object) -> None:
        new_mode = str(mode)
        if new_mode == self._opt_mode:
            return
        self._opt_mode = new_mode
        if not self.is_busy():
            self._optimize_btn.setText(self._cta_text_for_mode(self._budget_slider.value()))
            self._optimize_btn.updateGeometry()

        # Reset displayed view cleanly to match selected mode
        self._pareto_banner.setVisible(False)
        self._episode_banner.setVisible(False)
        if self._opt_mode == "pareto" and self._pareto_suite and self._pareto_suite.points:
            self._pareto_banner.setVisible(True)
            self._apply_pareto_point(self._active_pareto_idx)
        elif self._opt_mode == "series" and self._series_results:
            self._episode_banner.setVisible(True)
            winner = self._series_winner_key()
            for algo in T.ALGOS:
                self._render_series_card(algo.key, winner=(algo.key == winner))
            self._select_series_algorithm(self._active_algorithm or winner)
        elif self._opt_mode == "single" and self._results and self._pareto_suite is None:
            self._restore_summary()
        else:
            self._selected_tracks = []
            self._show_solver_standby()
            self._tracklist_title.setText(
                f"Kho nhạc ({len(self._tracks):,} bài)" if self._tracks else "Kho nhạc"
            )
            self._populate_track_table()
            self._apply_track_filter()
            self._sync_secondary_buttons()
            self.state_changed.emit()

    def _sync_year_controls_from_tracks(self, tracks: list[TrackRecord]) -> None:
        min_y, max_y, valid = playlist_year_bounds(tracks)
        self._min_year = min_y
        self._max_year = max_y
        self._has_valid_years = valid

        self._year_slider.blockSignals(True)
        if not valid:
            self._year_range_lbl.setText("Năm ra mắt (chưa rõ năm)")
            self._year_slider.setRange(min_y, max_y)
            self._year_slider.setValue(max_y)
            self._year_slider.setEnabled(False)
            self._year_val.setText("Mọi năm")
            self._year_jump_chips.set_chips_enabled(False)
        elif min_y == max_y:
            self._year_range_lbl.setText(f"Năm ra mắt ({min_y})")
            self._year_slider.setRange(min_y, max_y)
            self._year_slider.setValue(max_y)
            self._year_slider.setEnabled(False)
            self._year_val.setText(f"Năm {max_y}")
            self._year_jump_chips.set_item_label(0, f"Nhạc mới ({max_y})")
            self._year_jump_chips.set_item_label(1, f"Nhạc cũ ({min_y})")
            self._year_jump_chips.set_chips_enabled(False)
        else:
            self._year_range_lbl.setText(f"Năm ra mắt ({min_y} – {max_y})")
            prev_val = self._year_slider.value()
            prev_mode = self._year_jump_chips.current_value()
            self._year_slider.setRange(min_y, max_y)
            self._year_slider.setEnabled(True)
            self._year_jump_chips.set_chips_enabled(True)
            self._year_jump_chips.set_item_label(0, f"Nhạc mới ({max_y})")
            self._year_jump_chips.set_item_label(1, f"Nhạc cũ ({min_y})")

            if prev_mode == "oldest":
                target_y = min_y
            elif prev_mode == "newest":
                target_y = max_y
            else:
                target_y = max(min_y, min(max_y, prev_val))
            self._year_slider.setValue(target_y)
            self._year_val.setText(f"Quanh năm {target_y}")
            if target_y == max_y:
                self._year_jump_chips.set_value("newest", emit=False, animate=False)
            elif target_y == min_y:
                self._year_jump_chips.set_value("oldest", emit=False, animate=False)
            else:
                self._year_jump_chips.clear_selection()
        self._year_slider.blockSignals(False)

    def _on_year_jump_clicked(self, which: object) -> None:
        if not self._has_valid_years:
            return
        target = self._max_year if str(which) == "newest" else self._min_year
        self._year_slider.blockSignals(True)
        self._year_slider.setValue(target)
        self._year_slider.blockSignals(False)
        self._year_val.setText(f"Quanh năm {target}")

    @Slot(int)
    def _on_year_slider_changed(self, yr: int) -> None:
        self._year_val.setText(f"Quanh năm {yr}")
        if yr == self._max_year:
            self._year_jump_chips.set_value("newest", emit=False, animate=True)
        elif yr == self._min_year:
            self._year_jump_chips.set_value("oldest", emit=False, animate=True)
        else:
            self._year_jump_chips.clear_selection()

    def _on_diversity_mode_changed(self, mode: object) -> None:
        self._diversity_mode = str(mode)

    @Slot(int)
    def _on_pop_balance_changed(self, pop_pct: int) -> None:
        yr_pct = 100 - pop_pct
        self._pop_val.setText(f"Bài nổi {pop_pct}% · Năm {yr_pct}%")

    def _update_connection_caption(self) -> None:
        configured = is_spotify_configured()
        self._setup_btn.setText("Đã kết nối" if configured else "Kết nối")
        self._setup_btn.setToolTip(
            "Xem hoặc đổi Client ID của Spotify"
            if configured
            else "Thiết lập Spotify Web API"
        )
        self._setup_btn.updateGeometry()
        self.state_changed.emit()

    @Slot()
    def _open_spotify_setup(self) -> bool:
        if self.is_busy():
            self.cancel_active_task()
            if self._active_thread is not None:
                self._active_thread.wait(600)
        dlg = SpotifySetupDialog(self)
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        self._update_connection_caption()
        if accepted:
            self._set_status(
                "Đã ngắt kết nối Spotify." if dlg.disconnected else "Đã lưu Client ID."
            )
        return accepted and not dlg.disconnected

    @Slot(str)
    def _on_url_input_changed(self, text: str) -> None:
        self._paste_btn.setVisible(not bool(text.strip()))
        if "?si=" in text and "spotify.com/" in text:
            cleaned = text.strip().split("?si=")[0]
            if cleaned != text:
                self._url_input.blockSignals(True)
                self._url_input.setText(cleaned)
                self._url_input.blockSignals(False)

    @Slot()
    def _paste_playlist_url(self) -> None:
        from PySide6.QtWidgets import QApplication

        clip = QApplication.clipboard().text().strip().strip('"')
        if not clip:
            self.toast_requested.emit("Bộ nhớ tạm đang trống", "info")
            return
        if "?si=" in clip and "spotify.com/" in clip:
            clip = clip.split("?si=")[0]
        self._url_input.setText(clip)
        self._url_input.setFocus()
        if "spotify" in clip.lower():
            self.toast_requested.emit(
                "Đã dán liên kết Spotify — bấm Tải để nạp", "accent"
            )

    @Slot(str)
    def _on_search_changed(self, text: str) -> None:
        self._search_query = text.strip().lower()
        self._clear_search_btn.setVisible(bool(text))
        self._apply_track_filter()

    @Slot(str)
    def _set_status(self, text: str) -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setVisible(bool(text))

    def _show_solver_standby(self) -> None:
        for algo in T.ALGOS:
            headline, meta = _STANDBY_SPECS[algo.key]
            self._algo_cards[algo.key].show_standby(headline, meta, "")

    def _select_budget_preset(self, minutes: object) -> None:
        self._budget_slider.setValue(int(minutes))

    @Slot(int)
    def _on_budget_slider_changed(self, minutes: int) -> None:
        self._budget_badge.setText(f"{minutes} phút")
        if not self.is_busy():
            self._optimize_btn.setText(self._cta_text_for_mode(minutes))
            self._optimize_btn.updateGeometry()
        if minutes in (30, 45, 60, 90):
            self._preset_chips.set_value(minutes, emit=False, animate=True)
        else:
            self._preset_chips.clear_selection()

    @Slot()
    def _update_boost_match_preview(self) -> None:
        terms = [
            t.strip().lower() for t in self._boost_input.text().split(",") if t.strip()
        ]
        if not terms or not self._tracks:
            self._boost_badge.setText("")
            return
        matches = sum(
            1
            for track in self._tracks
            if any(term in track.artists.lower() for term in terms)
        )
        self._boost_badge.setText(f"Có {matches:,} bài" if matches else "Chưa có bài nào")
        self._boost_badge.setStyleSheet(
            f"color: {self._pal.accent_text if matches else self._pal.muted}; font-weight: 600;"
        )

    def _sync_secondary_buttons(self) -> None:
        self._export_csv_btn.setEnabled(self.can_export())
        if self._busy_mode == "create":
            self._save_spotify_btn.setEnabled(True)
            self._save_spotify_btn.setText("Hủy")
            self._save_spotify_btn.set_glyph("stop")
            self._save_spotify_btn.set_tone("warning")
        else:
            self._save_spotify_btn.setEnabled(self.can_create_playlist())
            self._save_spotify_btn.setText("Lưu lên Spotify")
            self._save_spotify_btn.set_glyph("playlist")
            self._save_spotify_btn.set_tone("dark")
        self._save_spotify_btn.updateGeometry()

    # ── Loading tracks (any count: <10 to >5,000 tracks) ────────────────
    def _set_loaded_tracks(
        self, tracks: list[TrackRecord], source_label: str
    ) -> None:
        self._tracks = list(tracks)
        self._opt_tracks = list(tracks)
        self._source_name = source_label
        self._results.clear()
        self._single_oracle = None
        self._series_results.clear()
        self._pareto_suite = None
        self._selected_tracks = []
        self._active_algorithm = ""
        self._pareto_banner.setVisible(False)
        self._episode_banner.setVisible(False)

        total_sec = sum(tr.duration_sec for tr in self._tracks)
        total_min = max(1, total_sec // 60)
        self._hero_title.setText(
            f"{source_label} · {len(self._tracks):,} bài ({format_duration_long(total_sec)})"
        )
        self._sync_year_controls_from_tracks(self._tracks)

        # Auto-adapt target duration slider if loaded playlist is shorter than current target
        if self._tracks and total_min < self._budget_slider.value():
            self._budget_slider.setValue(max(5, total_min))

        self._show_solver_standby()
        self._tracklist_title.setText(f"Kho nhạc ({len(self._tracks):,} bài)")
        self._progress_bar.set_running(False)
        self._progress_bar.set_progress(0.0, animate=False)

        self._populate_track_table()
        self._apply_track_filter()
        self._optimize_btn.setEnabled(bool(self._tracks))
        self._sync_secondary_buttons()
        self._update_boost_match_preview()
        self._set_status("")
        self.state_changed.emit()

    @Slot()
    def _load_sample_dataset(self) -> None:
        if self.is_busy():
            return
        try:
            tracks = load_tracks_from_csv(SAMPLE_CSV_PATH)
            self._set_loaded_tracks(tracks, "Kho mẫu")
        except Exception as exc:
            self._set_status(f"Không đọc được kho mẫu: {exc}")

    @Slot()
    def _import_local_csv(self) -> None:
        if self.is_busy():
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Mở tệp CSV từ Exportify", "", "CSV Files (*.csv)"
        )
        if not file_path:
            return
        try:
            tracks = load_tracks_from_csv(file_path)
            self._set_loaded_tracks(tracks, Path(file_path).stem)
            self.toast_requested.emit(
                f"Đã nạp {len(tracks):,} bài từ {Path(file_path).name}", "accent"
            )
        except Exception as exc:
            self._set_status(f"Không đọc được tệp CSV: {exc}")

    @Slot()
    def cancel_active_task(self) -> None:
        if not self.is_busy():
            return
        self._cancel_event.set()
        self._set_status("Đang hủy…")

    def _set_controls_busy(self, busy: bool) -> None:
        for button in (self._sample_btn, self._import_btn):
            button.setEnabled(not busy)
        self._opt_mode_chips.set_chips_enabled(not busy)
        self._diversity_chips.set_chips_enabled(not busy)
        self._setup_btn.setEnabled(True)

        if busy and self._busy_mode == "fetch":
            self._fetch_btn.setEnabled(True)
            self._fetch_btn.setText("Hủy")
            self._fetch_btn.set_glyph("stop")
            self._fetch_btn.set_tone("warning")
        else:
            self._fetch_btn.setEnabled(not busy)
            self._fetch_btn.setText("Tải")
            self._fetch_btn.set_glyph("")
            self._fetch_btn.set_tone("dark_outline")
        self._fetch_btn.updateGeometry()

        minutes = self._budget_slider.value()
        if busy and self._busy_mode == "optimize":
            self._optimize_btn.setEnabled(True)
            self._optimize_btn.setText("Dừng")
            self._optimize_btn.set_glyph("stop")
            self._optimize_btn.set_tone("warning")
        else:
            self._optimize_btn.setEnabled((not busy) and bool(self._tracks))
            self._optimize_btn.setText(self._cta_text_for_mode(minutes))
            self._optimize_btn.set_glyph("play")
            self._optimize_btn.set_tone("lime")
        self._optimize_btn.updateGeometry()

        self._sync_secondary_buttons()
        self.state_changed.emit()

    def _launch_worker(self, worker: QObject, mode: str) -> None:
        self._busy_mode = mode
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_worker_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._active_thread = thread
        self._active_worker = worker
        self._set_controls_busy(True)
        thread.start()

    @Slot()
    def _on_worker_thread_finished(self) -> None:
        self._active_thread = None
        self._active_worker = None
        self._busy_mode = ""
        self._set_controls_busy(False)
        if self._shutdown_requested:
            self.shutdown_ready.emit()

    @Slot()
    def _fetch_spotify_playlist(self) -> None:
        if self.is_busy():
            if self._busy_mode == "fetch":
                self.cancel_active_task()
            return
        url = self._url_input.text().strip()
        if not url:
            self._set_status("Dán liên kết playlist trước khi bấm Tải.")
            self._url_input.setFocus()
            return

        if not is_spotify_configured() and not self._open_spotify_setup():
            return

        self._cancel_event = Event()
        self._set_status("Đang kết nối Spotify và đọc danh sách bài hát…")
        worker = _FetchPlaylistWorker(url, self._cancel_event)
        worker.progress.connect(self._on_fetch_progress)
        worker.completed.connect(self._on_fetch_completed)
        worker.failed.connect(self._set_status)
        self._launch_worker(worker, "fetch")

    @Slot(int, int)
    def _on_fetch_progress(self, fetched: int, total: int) -> None:
        self._set_status(f"Đang tải {fetched:,} / {total:,} bài từ playlist…")

    @Slot(str, list)
    def _on_fetch_completed(self, title: str, tracks: list[TrackRecord]) -> None:
        self._set_loaded_tracks(tracks, title)
        min_y, max_y, valid = playlist_year_bounds(tracks)
        yr_info = f" ({min_y}–{max_y})" if valid and min_y != max_y else ""
        self.toast_requested.emit(
            f"Đã tải {len(tracks):,} bài từ “{title}”{yr_info}", "accent"
        )

    # ── Optimising (Single / Pareto / Max Disjoint Series) ──────────────
    @Slot()
    def run_optimization(self) -> None:
        if self.is_busy():
            if self._busy_mode == "optimize":
                self.cancel_active_task()
            return
        if not self._tracks:
            return

        self._cancel_event = Event()
        for vessel_card in self._algo_cards.values():
            vessel_card.show_busy("Chờ", "", 0.0, active=False)
        self._progress_bar.set_progress(0.04, animate=False)
        self._progress_bar.set_running(True)

        pop_w = float(self._pop_slider.value())
        rec_w = float(100 - self._pop_slider.value())
        target_yr = int(self._year_slider.value()) if self._has_valid_years else None

        self._set_status("Đang giải tối ưu…")
        worker = _TimeBoxWorker(
            opt_mode=self._opt_mode,
            tracks=list(self._tracks),
            target_minutes=self._budget_slider.value(),
            popularity_weight=pop_w,
            recency_weight=rec_w,
            target_year=target_yr,
            boost_artist=self._boost_input.text(),
            dataset_label=self._source_name or "Spotify Playlist",
            diversity_mode=self._diversity_mode,
            cancel_event=self._cancel_event,
        )
        worker.progress.connect(self._on_run_progress)
        worker.completed.connect(self._on_optimization_completed)
        worker.failed.connect(self._on_opt_failed)
        self._launch_worker(worker, "optimize")

    @Slot(int, int, str)
    def _on_run_progress(self, done: int, total: int, name: str) -> None:
        self._progress_bar.set_progress(
            done / max(1, total), animate=True, duration=140
        )
        if name in self._algo_cards:
            for k, card_w in self._algo_cards.items():
                if k == name:
                    card_w.show_busy("Đang giải…", "", 0.55)
            self._set_status(f"{T.algo_short(name)} ({done}/{total})")

    @Slot(str)
    def _on_opt_failed(self, err: str) -> None:
        self._progress_bar.set_running(False)
        self._progress_bar.set_progress(0.0, animate=False)
        self._restore_summary()
        self._set_status(f"Không xếp được playlist: {err}")

    @Slot(str, object)
    def _on_optimization_completed(self, mode: str, payload: object) -> None:
        self._progress_bar.set_running(False)
        if mode == "pareto":
            suite: ParetoSuiteResult = payload  # type: ignore[assignment]
            if not suite.points:
                self._progress_bar.set_progress(0.0, animate=False)
                self._show_solver_standby()
                return
            self._progress_bar.complete_with_pulse()
            self._pareto_suite = suite
            self._boosted_uris = suite.boosted_uris
            # Deduplicated track list aligns 1-to-1 with Pareto solutions
            seen_u: set[str] = set()
            self._opt_tracks = []
            for tr in self._tracks:
                if tr.track_uri not in seen_u:
                    seen_u.add(tr.track_uri)
                    self._opt_tracks.append(tr)

            self._active_pareto_idx = max(
                0, min(suite.vikor_compromise_index, len(suite.points) - 1)
            )
            self._active_algorithm = ""
            self._pareto_banner.setVisible(True)
            self._episode_banner.setVisible(False)
            self._pareto_banner.set_suite_points(suite.points, self._active_pareto_idx)
            self._apply_pareto_point(self._active_pareto_idx)
            return

        if mode == "series":
            unique_tracks, series_map, scores_by_uri, boosted_uris, _ = payload  # type: ignore[misc]
            if not series_map:
                self._progress_bar.set_progress(0.0, animate=False)
                self._show_solver_standby()
                return
            self._progress_bar.complete_with_pulse()
            self._opt_tracks = unique_tracks
            self._series_results = series_map
            self._results.clear()
            self._pareto_suite = None
            self._scores_by_uri = scores_by_uri
            self._boosted_uris = boosted_uris

            self._pareto_banner.setVisible(False)
            self._episode_banner.setVisible(True)

            winner_name = self._series_winner_key()
            ranked = sorted(
                series_map.keys(),
                key=lambda k: (
                    series_map[k].episode_count,
                    round(series_map[k].min_episode_value, 2),
                    round(series_map[k].total_value, 2),
                ),
                reverse=True,
            )
            self._rank_fills = {
                nm: lvl for nm, lvl in zip(ranked, (0.84, 0.66, 0.48, 0.34))
            }
            for algo in T.ALGOS:
                self._render_series_card(algo.key, winner=(algo.key == winner_name))
            self._select_series_algorithm(winner_name)
            return

        # Single mode
        unique_tracks, results, scores_by_uri, boosted_uris, _, oracle = payload  # type: ignore[misc]
        if not results:
            self._progress_bar.set_progress(0.0, animate=False)
            self._restore_summary()
            return

        self._progress_bar.complete_with_pulse()
        self._opt_tracks = unique_tracks
        self._results = results
        self._single_oracle = oracle
        self._pareto_suite = None
        self._series_results.clear()
        self._scores_by_uri = scores_by_uri
        self._boosted_uris = boosted_uris
        self._pareto_banner.setVisible(False)
        self._episode_banner.setVisible(False)

        self._rank_and_render_single_cards(results)

    def _rank_and_render_single_cards(
        self, results: dict[str, OptimizationResult], preferred_algo: str = ""
    ) -> None:
        ranked_keys = sorted(
            results.keys(),
            key=lambda name: (
                round(results[name].best_value, 4),
                -results[name].runtime_ms,
            ),
            reverse=True,
        )
        winner_name = ranked_keys[0]
        self._rank_fills = {
            name: lvl for name, lvl in zip(ranked_keys, (0.84, 0.66, 0.48, 0.34))
        }
        for algo in T.ALGOS:
            self._render_result_card(algo.key, winner=(algo.key == winner_name))
        pick = (
            preferred_algo
            if preferred_algo in results
            else winner_name
        )
        self._select_algorithm_view(pick)

    # ── Pareto Frontier interaction ─────────────────────────────────────
    @Slot(int)
    def _on_pareto_point_selected(self, idx: int) -> None:
        self._apply_pareto_point(idx)

    def _apply_pareto_point(self, idx: int) -> None:
        if self._pareto_suite is None or not (0 <= idx < len(self._pareto_suite.points)):
            return
        self._active_pareto_idx = idx
        pt = self._pareto_suite.points[idx]
        self._results = pt.results_by_algo
        self._scores_by_uri = pt.scores_by_uri
        self._pareto_banner.set_active_index(idx)
        self._rank_and_render_single_cards(
            pt.results_by_algo, preferred_algo=self._active_algorithm
        )

    # ── Disjoint Multi-Episode interaction ──────────────────────────────
    def _series_winner_key(self) -> str:
        return max(
            self._series_results.keys(),
            key=lambda k: (
                self._series_results[k].episode_count,
                round(self._series_results[k].min_episode_value, 2),
                round(self._series_results[k].total_value, 2),
            ),
        )

    def _render_series_card(self, algo_key: str, winner: bool) -> None:
        vessel_card = self._algo_cards[algo_key]
        sr = self._series_results.get(algo_key)
        if sr is None or not sr.episodes:
            headline, meta = _STANDBY_SPECS[algo_key]
            vessel_card.show_standby(headline, meta, "Chưa đủ thời lượng chia phần")
            return
        rank_fill = getattr(self, "_rank_fills", {}).get(algo_key, 0.55)
        vessel_card.show_result(
            float(sr.episode_count),
            formatter=lambda v: f"{int(round(v))} phần",
            meta=f"{sr.total_tracks_packed:,}/{sr.unique_pool_count:,} bài · Không lặp",
            detail=f"~{format_duration_mmss(sr.mean_duration_sec)} / phần",
            fill=rank_fill,
            winner=winner,
        )

    def _select_series_algorithm(self, algorithm_name: str) -> None:
        sr = self._series_results.get(algorithm_name)
        if sr is None:
            return
        self._active_algorithm = algorithm_name
        for name, vessel_card in self._algo_cards.items():
            vessel_card.set_selected(name == algorithm_name)

        self._active_episode_idx = min(
            self._active_episode_idx, max(0, len(sr.episodes) - 1)
        )
        self._episode_banner.set_series(
            sr.episodes,
            packed_count=sr.total_tracks_packed,
            pool_count=sr.unique_pool_count,
            active_idx=self._active_episode_idx,
        )
        self._apply_episode_to_table(self._active_episode_idx)

    @Slot(int)
    def _on_episode_selected(self, ep_idx: int) -> None:
        self._apply_episode_to_table(ep_idx)

    def _apply_episode_to_table(self, ep_idx: int) -> None:
        sr = self._series_results.get(self._active_algorithm)
        if sr is None or not (0 <= ep_idx < len(sr.episodes)):
            self._selected_tracks = []
            self._populate_track_table()
            self._apply_track_filter()
            self._sync_secondary_buttons()
            return

        self._active_episode_idx = ep_idx
        ep = sr.episodes[ep_idx]
        self._selected_tracks = [
            self._opt_tracks[i]
            for i in ep.track_indices
            if 0 <= i < len(self._opt_tracks)
        ]
        self._tracklist_title.setText(
            f"Phần {ep.episode_number}/{sr.episode_count} · "
            f"{ep.track_count} bài ({format_duration_mmss(ep.total_weight)} / "
            f"{format_duration_mmss(ep.capacity)})"
        )
        self._set_status("")
        self._populate_track_table()
        self._apply_track_filter()
        self._sync_secondary_buttons()
        self.state_changed.emit()

    # ── Single / Pareto algorithm card selection ────────────────────────
    def _render_result_card(self, algo_key: str, winner: bool) -> None:
        vessel_card = self._algo_cards[algo_key]
        result = self._results.get(algo_key)
        if result is None:
            headline, meta = _STANDBY_SPECS[algo_key]
            vessel_card.show_standby(headline, meta, "Bị dừng trước khi chạy")
            return
        rank_fill = getattr(self, "_rank_fills", {}).get(algo_key, 0.55)
        if self._opt_mode == "single" and self._single_oracle is not None:
            gap = self._single_oracle.optimality_gap_pct(result.best_value)
            ref_tag = "OPT" if self._single_oracle.is_exact else "LP"
            detail_txt = f"Lệch {ref_tag} {gap:.2f}% · {result.runtime_ms:,.0f} ms"
        else:
            detail_txt = f"Lấp đầy {result.utilization_pct:.2f}% · {result.runtime_ms:,.0f} ms"
        vessel_card.show_result(
            result.best_value,
            formatter=lambda v: f"{v:,.1f} điểm",
            meta=(
                f"{result.selected_count} bài · "
                f"{format_duration_mmss(result.total_weight)} / "
                f"{format_duration_mmss(result.capacity)}"
            ),
            detail=detail_txt,
            fill=rank_fill,
            winner=winner,
        )

    @Slot(str)
    def _select_algorithm_view(self, algorithm_name: str) -> None:
        if self._opt_mode == "series" and self._series_results:
            self._select_series_algorithm(algorithm_name)
            return

        result = self._results.get(algorithm_name)
        if result is None:
            return

        self._active_algorithm = algorithm_name
        for name, vessel_card in self._algo_cards.items():
            vessel_card.set_selected(name == algorithm_name)

        pool = self._opt_tracks if self._opt_tracks else self._tracks
        selected = [
            pool[idx]
            for idx, bit in enumerate(result.best_solution)
            if bit and idx < len(pool)
        ]
        selected.sort(
            key=lambda tr: self._scores_by_uri.get(tr.track_uri, 0.0),
            reverse=True,
        )
        self._selected_tracks = selected

        short_name = T.algo_short(algorithm_name)
        uniq_artists = len(
            {tr.artists.split(",")[0].strip().lower() for tr in selected}
        )
        if self._opt_mode == "pareto" and self._pareto_suite is not None:
            pt = self._pareto_suite.points[self._active_pareto_idx]
            vikor_badge = " ★ VIKOR" if pt.is_vikor_compromise else ""
            self._tracklist_title.setText(
                f"{pt.short_label}{vikor_badge} · {len(selected)} bài · {uniq_artists} ca sĩ ({format_duration_mmss(result.total_weight)})"
            )
        else:
            self._tracklist_title.setText(
                f"{short_name} · {len(selected)} bài · {uniq_artists} ca sĩ · "
                f"{format_duration_mmss(result.total_weight)} / {format_duration_mmss(result.capacity)}"
            )
        self._set_status("")

        self._populate_track_table()
        self._apply_track_filter()
        self._sync_secondary_buttons()
        self.state_changed.emit()

    def _restore_summary(self) -> None:
        if self._opt_mode == "series" and self._series_results:
            winner = self._series_winner_key()
            for algo in T.ALGOS:
                self._render_series_card(algo.key, winner=(algo.key == winner))
            self._select_series_algorithm(self._active_algorithm or winner)
            return
        if not self._results:
            self._show_solver_standby()
            self._set_status("")
            return
        winner_name = max(
            self._results, key=lambda name: round(self._results[name].best_value, 4)
        )
        for algo in T.ALGOS:
            self._render_result_card(algo.key, winner=(algo.key == winner_name))
        self._select_algorithm_view(self._active_algorithm or winner_name)

    # ── Table ───────────────────────────────────────────────────────────
    def _displayed_tracks(self) -> list[TrackRecord]:
        return self._selected_tracks if self._has_any_result() else self._tracks

    def _populate_track_table(self) -> None:
        tracks = self._displayed_tracks()
        has_res = self._has_any_result()
        self._table.animate_winner_row(-1)
        self._table.setRowCount(len(tracks))

        col5_title = "Độ hợp" if has_res else "Phổ biến"
        self._table.horizontalHeaderItem(5).setText(col5_title)

        mono = make_table_mono_font(12, bold=False)
        mono_bold = make_table_mono_font(12, bold=True)
        title_font = make_ui_font(13, QFont.Weight.DemiBold)
        body_font = make_ui_font(13, QFont.Weight.Normal)
        muted = QColor(self._pal.muted)
        accent = QColor(self._pal.accent_text)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

        for row, track in enumerate(tracks):
            self._table.setRowHeight(row, 40)
            score = self._scores_by_uri.get(track.track_uri, 0.0)
            boosted = track.track_uri in self._boosted_uris
            yr = extract_track_year(track)
            year_txt = str(yr) if yr is not None else "—"

            if has_res:
                last = f"★ {score:.0f}" if boosted else f"{score:.0f}"
            else:
                last = str(track.popularity)

            cells = (
                (str(row + 1), mono, muted, left),
                (track.name, title_font, None, left),
                (track.artists, body_font, muted, left),
                (year_txt, mono, muted, right),
                (track.duration_formatted, mono, None, right),
                (last, mono_bold, accent if (has_res and boosted) else None, right),
            )
            for col, (text, font, color, align) in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setFont(font)
                item.setTextAlignment(align)
                if color is not None:
                    item.setForeground(color)
                self._table.setItem(row, col, item)

    def _apply_track_filter(self) -> None:
        query = self._search_query
        tracks = self._displayed_tracks()
        visible = 0
        for row, track in enumerate(tracks):
            match = (
                not query
                or query in track.name.lower()
                or query in track.artists.lower()
                or query in track.album.lower()
            )
            self._table.setRowHidden(row, not match)
            visible += match

        total = len(tracks)
        self._count_pill.setText(
            f"{visible:,}/{total:,}" if query else f"{total:,} bài"
        )
        if visible:
            self._tracklist_stack.setCurrentWidget(self._table)
        elif tracks or self._has_any_result():
            self._tracklist_empty.setText(
                f"Không có bài nào khớp “{self._search_input.text().strip()}”."
                if query
                else "Không bài nào vừa thời lượng này. Thử tăng thời lượng."
            )
            self._tracklist_stack.setCurrentWidget(self._tracklist_empty)

    # ── Export & publish ────────────────────────────────────────────────
    def _current_target_minutes(self) -> int:
        if self._opt_mode == "series" and self._active_algorithm in self._series_results:
            return max(1, self._series_results[self._active_algorithm].capacity_per_episode // 60)
        if self._active_algorithm in self._results:
            return max(1, self._results[self._active_algorithm].capacity // 60)
        return self._budget_slider.value()

    @Slot()
    def export_tracklist(self) -> None:
        if not self._selected_tracks:
            return
        minutes = self._current_target_minutes()
        suffix = (
            f"_tap{self._active_episode_idx + 1}"
            if self._opt_mode == "series"
            else ""
        )
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất playlist ra CSV",
            f"spotify_timebox_{minutes}m{suffix}.csv",
            "CSV Files (*.csv)",
        )
        if not file_path:
            return
        try:
            saved = export_tracklist_csv(
                file_path=file_path,
                tracks=self._selected_tracks,
                scores_by_uri=self._scores_by_uri,
                boosted_uris=self._boosted_uris,
                algorithm_name=self._active_algorithm,
                target_minutes=minutes,
            )
            self._set_status(f"Đã lưu {saved.name}")
            self.toast_requested.emit(
                f"Đã xuất {len(self._selected_tracks)} bài ra {saved.name}", "accent"
            )
        except Exception as exc:
            self._set_status(f"Không ghi được tệp CSV: {exc}")
            self.toast_requested.emit("Không ghi được tệp CSV", "warning")

    @Slot()
    def export_all_episodes_csv(self) -> None:
        sr = self._series_results.get(self._active_algorithm)
        if sr is None or not sr.episodes:
            return
        minutes = max(1, sr.capacity_per_episode // 60)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu tất cả các phần nhạc ra CSV",
            f"spotify_{sr.episode_count}_phan_{minutes}p.csv",
            "CSV Files (*.csv)",
        )
        if not file_path:
            return
        try:
            episodes_tracks = [
                (
                    ep.episode_number,
                    [
                        self._opt_tracks[i]
                        for i in ep.track_indices
                        if 0 <= i < len(self._opt_tracks)
                    ],
                )
                for ep in sr.episodes
            ]
            saved = export_episodes_csv(
                file_path=file_path,
                episodes_tracks=episodes_tracks,
                scores_by_uri=self._scores_by_uri,
                boosted_uris=self._boosted_uris,
                algorithm_name=self._active_algorithm,
                target_minutes=minutes,
            )
            self._set_status(f"Đã lưu đủ {sr.episode_count} phần: {saved.name}")
            self.toast_requested.emit(
                f"Đã lưu tất cả {sr.episode_count} phần ({sr.total_tracks_packed:,} bài) ra {saved.name}",
                "accent",
            )
        except Exception as exc:
            self._set_status(f"Không ghi được tệp CSV: {exc}")
            self.toast_requested.emit("Không ghi được tệp CSV", "warning")

    @Slot()
    def prompt_create_playlist(self) -> None:
        if self.is_busy():
            if self._busy_mode == "create":
                self.cancel_active_task()
            return
        if not self._selected_tracks:
            return
        if not is_spotify_configured() and not self._open_spotify_setup():
            return

        minutes = self._current_target_minutes()
        short_algo = T.algo_short(self._active_algorithm)
        total_eps = 1
        active_ep_num = 1

        if self._opt_mode == "series" and self._active_algorithm in self._series_results:
            sr = self._series_results[self._active_algorithm]
            total_eps = sr.episode_count
            active_ep_num = self._active_episode_idx + 1
            default_title = f"Playlist {minutes} phút · Phần {active_ep_num}/{total_eps}"
        elif self._opt_mode == "pareto" and self._pareto_suite is not None:
            pt = self._pareto_suite.points[self._active_pareto_idx]
            default_title = f"{pt.title} · {minutes} phút"
        else:
            default_title = f"Playlist {minutes} phút"

        dialog = _CreatePlaylistDialog(
            default_title=default_title,
            total_episodes=total_eps,
            active_episode_num=active_ep_num,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        base_title = dialog.playlist_title or default_title
        payload: list[tuple[str, str, list[str]]] = []

        if (
            self._opt_mode == "series"
            and dialog.is_batch_series
            and self._active_algorithm in self._series_results
        ):
            sr = self._series_results[self._active_algorithm]
            ep_start, ep_end = dialog.episode_range
            prefix = base_title.split("· Phần")[0].strip() or f"Playlist {minutes} phút"
            for ep in sr.episodes:
                if ep_start <= ep.episode_number <= ep_end:
                    uris = [
                        self._opt_tracks[i].track_uri
                        for i in ep.track_indices
                        if 0 <= i < len(self._opt_tracks)
                    ]
                    payload.append(
                        (
                            f"{prefix} · Phần {ep.episode_number}/{sr.episode_count}",
                            f"Phần {ep.episode_number}/{sr.episode_count} ({minutes} phút, không lặp bài)",
                            uris,
                        )
                    )
        else:
            payload.append(
                (
                    base_title,
                    f"KnapSpot · {minutes} phút ({short_algo})",
                    [tr.track_uri for tr in self._selected_tracks],
                )
            )

        self._set_status(
            f"Đang tạo {len(payload)} playlist trên Spotify (bấm Hủy để ngắt)…"
            if len(payload) > 1
            else f"Đang tạo playlist “{base_title}” (bấm Hủy để ngắt)…"
        )
        self._cancel_event = Event()
        worker = _CreatePlaylistWorker(
            episodes_payload=payload,
            public=dialog.is_public,
            cancel_event=self._cancel_event,
        )
        worker.progress.connect(
            lambda d, tot: self._set_status(
                f"Đã lưu {d}/{tot} phần nhạc lên Spotify…"
            )
        )
        worker.completed.connect(self._on_playlist_created)
        worker.failed.connect(self._set_status)
        self._launch_worker(worker, "create")

    @Slot(list)
    def _on_playlist_created(self, urls: list[str]) -> None:
        if not urls:
            return
        if len(urls) == 1:
            self._set_status(f"Đã lưu playlist: {urls[0]}")
            self.toast_requested.emit(
                "Đã tạo playlist trên Spotify thành công!", "accent"
            )
        else:
            self._set_status(
                f"Đã lưu đủ {len(urls)} phần lên Spotify (phần đầu: {urls[0]})"
            )
            self.toast_requested.emit(
                f"Đã lưu thành công {len(urls)} phần lên Spotify!", "accent"
            )

    def shutdown_workers(self) -> None:
        if self._active_thread is not None:
            self._shutdown_requested = True
            self._set_status("Đang dừng tác vụ để đóng ứng dụng…")
            self._cancel_event.set()

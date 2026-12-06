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
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedLayout,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import OptimizationResult
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing
from services.csv_service import (
    ARTIST_BOOST_POINTS,
    TrackRecord,
    build_spotify_knapsack,
    export_tracklist_csv,
    format_duration_long,
    format_duration_mmss,
    load_tracks_from_csv,
)
from services.spotify_service import (
    SpotifyConfigError,
    SpotifyServiceError,
    create_spotify_playlist,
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
from ui.widgets.chrome import StudioDialog, card, hairline, label
from ui.widgets.elided_label import ElidedLabel
from ui.widgets.spotify_setup import SpotifySetupDialog

SAMPLE_CSV_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "sample_500_tracks.csv"
)

_STANDBY_SPECS: dict[str, tuple[str, str]] = {
    "Simulated Annealing": ("T₀ 1000 · α 0.992", "800 vòng lặp"),
    "Local Beam Search": ("Chùm k = 8", "200 thế hệ"),
    "Binary Firefly Algorithm": ("Quần thể 20 · β₀ 1", "110 thế hệ"),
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
    completed = Signal(dict, dict, set, int)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        tracks: list[TrackRecord],
        target_minutes: int,
        popularity_weight: float,
        recency_weight: float,
        prefer_newer: bool,
        boost_artist: str,
        dataset_label: str,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._tracks = tracks
        self._target_minutes = target_minutes
        self._popularity_weight = popularity_weight
        self._recency_weight = recency_weight
        self._prefer_newer = prefer_newer
        self._boost_artist = boost_artist
        self._dataset_label = dataset_label
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            problem, scores_by_uri, boosted_uris = build_spotify_knapsack(
                tracks=self._tracks,
                target_minutes=self._target_minutes,
                popularity_weight=self._popularity_weight,
                recency_weight=self._recency_weight,
                prefer_newer=self._prefer_newer,
                boost_artist_query=self._boost_artist,
                dataset_label=self._dataset_label,
            )

            results: dict[str, OptimizationResult] = {}
            steps = [
                (
                    "Simulated Annealing",
                    lambda: solve_simulated_annealing(
                        problem,
                        SimulatedAnnealingConfig(
                            initial_temp=1000.0,
                            cooling_rate=0.992,
                            max_iterations=800,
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
                            beam_width=8,
                            max_iterations=200,
                            stagnation_limit=15,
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
                            population_size=20,
                            max_iterations=110,
                            beta0=1.0,
                            gamma=0.5,
                            alpha=0.25,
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

            self.completed.emit(
                results, scores_by_uri, boosted_uris, problem.capacity
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class _CreatePlaylistWorker(QObject):
    completed = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(
        self,
        playlist_name: str,
        description: str,
        track_uris: list[str],
        public: bool,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self._name = playlist_name
        self._description = description
        self._track_uris = track_uris
        self._public = public
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            url = create_spotify_playlist(
                name=self._name,
                description=self._description,
                track_uris=self._track_uris,
                public=self._public,
                cancel_event=self._cancel_event,
            )
            self.completed.emit(url)
        except (SpotifyConfigError, SpotifyServiceError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Không thể tạo playlist: {exc}")
        finally:
            self.finished.emit()


class _CreatePlaylistDialog(StudioDialog):
    def __init__(
        self, default_title: str, track_count: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(
            "Lưu lên Spotify",
            "",
            width=420,
            parent=parent,
        )

        name_label = label("Tên playlist", "FieldLabel", self)
        self.body.addWidget(name_label)
        self._title_edit = QLineEdit(default_title, self)
        self._title_edit.setObjectName("Input")
        name_label.setBuddy(self._title_edit)
        self.body.addWidget(self._title_edit)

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
        self._source_name: str = ""
        self._results: dict[str, OptimizationResult] = {}
        self._scores_by_uri: dict[str, float] = {}
        self._boosted_uris: set[str] = set()
        self._active_algorithm: str = ""
        self._selected_tracks: list[TrackRecord] = []
        self._prefer_newer = True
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
        head_wrap.setFixedHeight(32)
        head_row = QHBoxLayout(head_wrap)
        head_row.setContentsMargins(4, 0, 4, 0)
        head_row.addWidget(label("Spotify Time-Boxer", "PageTitle", head_wrap))
        head_row.addStretch(1)
        root.addWidget(head_wrap)

        # Row 1: Hero Time-Box Bento Card (left) + Priority Criteria Card (right)
        top_bento = QHBoxLayout()
        top_bento.setSpacing(13)
        top_bento.addWidget(self._build_hero_timebox_card(), 6)
        top_bento.addWidget(self._build_priority_card(), 5)
        root.addLayout(top_bento)

        # Row 2: 3 Interactive Algorithm Switcher Cards (left stack) + Wide Tracklist Bento Card (right)
        bottom_bento = QHBoxLayout()
        bottom_bento.setSpacing(13)

        algo_col = QVBoxLayout()
        algo_col.setSpacing(10)
        for algo in T.ALGOS:
            vessel_card = AlgoVesselCard(
                algo, interactive=True, compact=True, parent=self
            )
            vessel_card.setFixedWidth(268)
            vessel_card.setToolTip("Bấm để xem danh sách bài hát của thuật toán này")
            vessel_card.clicked.connect(
                lambda checked=False, name=algo.key: self._select_algorithm_view(name)
            )
            self._algo_cards[algo.key] = vessel_card
            algo_col.addWidget(vessel_card, 1)
        bottom_bento.addLayout(algo_col, 0)

        bottom_bento.addWidget(self._build_tracklist_card(), 1)
        root.addLayout(bottom_bento, 1)

        self._update_connection_caption()
        self._show_solver_standby()

    def _build_hero_timebox_card(self) -> QFrame:
        hero = QFrame(self)
        hero.setObjectName("HeroCard")
        hero.setFixedHeight(214)
        lay = QVBoxLayout(hero)
        lay.setContentsMargins(20, 15, 20, 15)
        lay.setSpacing(8)

        # Top row inside Hero Card: Library badge + Quick source pills
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self._hero_title = ElidedLabel("Chưa có bài nào", hero)
        self._hero_title.setFont(make_ui_font(13, QFont.Weight.Bold))
        self._hero_title.setStyleSheet(f"color: {self._pal.accent_text};")
        top_row.addWidget(self._hero_title, 1)

        self._sample_btn = InvertingPillButton(
            "Kho mẫu", tone="dark_outline", pill_height=26, parent=hero
        )
        self._sample_btn.setToolTip("Nạp lại 500 bài mẫu đi kèm ứng dụng")
        self._sample_btn.clicked.connect(self._load_sample_dataset)
        top_row.addWidget(self._sample_btn)

        self._import_btn = InvertingPillButton(
            "Mở CSV",
            tone="dark_outline",
            pill_height=26,
            icon_name="folder",
            parent=hero,
        )
        self._import_btn.setToolTip("Mở tệp CSV xuất từ Exportify")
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
        self._budget_badge.setStyleSheet(f"color: {self._pal.text}; background: transparent;")
        mid_row.addWidget(self._budget_badge)

        slider_col = QVBoxLayout()
        slider_col.setSpacing(4)
        self._budget_slider = QSlider(Qt.Orientation.Horizontal, hero)
        self._budget_slider.setRange(10, 180)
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

        # Bottom row: Primary CTA pill + Spotify playlist URL fetch bar + status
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
        self._fetch_btn.setToolTip("Tải danh sách bài hát từ Spotify")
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
        pcard.setFixedHeight(214)
        vbox = QVBoxLayout(pcard)
        vbox.setContentsMargins(18, 14, 18, 14)
        vbox.setSpacing(6)

        head = QHBoxLayout()
        head.addWidget(label("Trọng số ưu tiên", "CardTitle", pcard), 1)
        self._rec_chips = LiquidSegmented(
            items=[("Nhạc mới", True), ("Nhạc cũ", False)],
            initial_value=True,
            expanding=False,
            chip_height=23,
            parent=pcard,
        )
        self._rec_chips.selection_changed.connect(self._set_recency_direction)
        head.addWidget(self._rec_chips)
        vbox.addLayout(head)

        def weight_row(text: str, value: int) -> tuple[QLabel, QSlider]:
            rhead = QHBoxLayout()
            rhead.addWidget(label(text, "FieldLabel", pcard), 1)
            readout = QLabel(f"{value}%", pcard)
            readout.setFont(make_table_mono_font(12, bold=True))
            readout.setStyleSheet(f"color: {self._pal.text};")
            rhead.addWidget(readout)
            vbox.addLayout(rhead)
            slider = QSlider(Qt.Orientation.Horizontal, pcard)
            slider.setRange(0, 100)
            slider.setValue(value)
            slider.setAccessibleName(text)
            slider.valueChanged.connect(self._on_weight_slider_changed)
            vbox.addWidget(slider)
            return readout, slider

        self._pop_val, self._pop_slider = weight_row("Độ phổ biến", 65)
        self._rec_val, self._rec_slider = weight_row("Năm phát hành", 35)

        boost_head = QHBoxLayout()
        boost_label = label(
            f"Nghệ sĩ ưu tiên (+{int(ARTIST_BOOST_POINTS)}đ)", "FieldLabel", pcard
        )
        boost_head.addWidget(boost_label, 1)
        self._boost_badge = label("", "Faint", pcard)
        boost_head.addWidget(self._boost_badge)
        vbox.addLayout(boost_head)

        self._boost_input = QLineEdit(pcard)
        self._boost_input.setObjectName("Input")
        self._boost_input.setPlaceholderText("Daft Punk, The Weeknd")
        self._boost_input.setToolTip("Nhập nhiều nghệ sĩ, cách nhau bằng dấu phẩy")
        boost_label.setBuddy(self._boost_input)
        self._boost_input.textChanged.connect(self._update_boost_match_preview)
        vbox.addWidget(self._boost_input)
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
        vbox.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)

        self._tracklist_title = ElidedLabel("Kho nhạc", frame)
        self._tracklist_title.setObjectName("CardTitle")
        header.addWidget(self._tracklist_title, 1)

        search = self._build_search_field(frame)
        search.setMinimumWidth(235)
        search.setMaximumWidth(328)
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
        self._table.setColumnWidth(0, 52)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for col in (0, 1, 2):
            self._table.horizontalHeaderItem(col).setTextAlignment(left)
        for col, col_w in ((3, 66), (4, 92), (5, 84)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self._table.setColumnWidth(col, col_w)
            self._table.horizontalHeaderItem(col).setTextAlignment(right)
        hdr.setMinimumSectionSize(52)

        self._tracklist_stack = QStackedLayout()
        self._tracklist_empty = label("Chưa có dữ liệu.", "Muted", frame)
        self._tracklist_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tracklist_empty.setWordWrap(True)
        self._tracklist_stack.addWidget(self._tracklist_empty)
        self._tracklist_stack.addWidget(self._table)
        vbox.addLayout(self._tracklist_stack, 1)
        return frame

    # ── Small state helpers ─────────────────────────────────────────────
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
            self.toast_requested.emit("Đã dán liên kết Spotify — bấm Tải để nạp", "accent")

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

    @Slot()
    def _on_weight_slider_changed(self) -> None:
        self._pop_val.setText(f"{self._pop_slider.value()}%")
        self._rec_val.setText(f"{self._rec_slider.value()}%")

    @Slot(int)
    def _on_budget_slider_changed(self, minutes: int) -> None:
        self._budget_badge.setText(f"{minutes} phút")
        if not self.is_busy():
            self._optimize_btn.setText(f"Xếp playlist {minutes} phút")
            self._optimize_btn.updateGeometry()
        if minutes in (30, 45, 60, 90):
            self._preset_chips.set_value(minutes, emit=False, animate=True)
        else:
            self._preset_chips.clear_selection()

    def _set_recency_direction(self, prefer_newer: object) -> None:
        self._prefer_newer = bool(prefer_newer)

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
        self._boost_badge.setText(f"{matches:,} bài khớp" if matches else "Không khớp")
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

    # ── Loading tracks ──────────────────────────────────────────────────
    def _set_loaded_tracks(
        self, tracks: list[TrackRecord], source_label: str
    ) -> None:
        self._tracks = tracks
        self._source_name = source_label
        self._results.clear()
        self._selected_tracks = []
        self._active_algorithm = ""

        self._hero_title.setText(source_label)
        self._show_solver_standby()

        self._tracklist_title.setText("Kho nhạc")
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
            self._set_loaded_tracks(tracks, "Kho 500 bài mẫu")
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
            self._set_loaded_tracks(tracks, Path(file_path).name)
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
        # Keep Kết nối always enabled so users can fix/disconnect Client ID even if a login stalled!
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
            self._optimize_btn.setText(f"Xếp playlist {minutes} phút")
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
        self._set_status("Đang mở trình duyệt xác thực Spotify (bấm Hủy để ngắt)…")
        worker = _FetchPlaylistWorker(url, self._cancel_event)
        worker.progress.connect(self._on_fetch_progress)
        worker.completed.connect(self._on_fetch_completed)
        worker.failed.connect(self._set_status)
        self._launch_worker(worker, "fetch")

    @Slot(int, int)
    def _on_fetch_progress(self, fetched: int, total: int) -> None:
        self._set_status(f"Đã tải {fetched}/{total} bài")

    @Slot(str, list)
    def _on_fetch_completed(self, title: str, tracks: list[TrackRecord]) -> None:
        self._set_loaded_tracks(tracks, title)

    # ── Optimising ──────────────────────────────────────────────────────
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

        self._set_status("Đang xếp…")
        worker = _TimeBoxWorker(
            tracks=list(self._tracks),
            target_minutes=self._budget_slider.value(),
            popularity_weight=float(self._pop_slider.value()),
            recency_weight=float(self._rec_slider.value()),
            prefer_newer=self._prefer_newer,
            boost_artist=self._boost_input.text(),
            dataset_label=self._source_name or "Spotify Playlist",
            cancel_event=self._cancel_event,
        )
        worker.progress.connect(self._on_run_progress)
        worker.completed.connect(self._on_optimization_completed)
        worker.failed.connect(self._on_opt_failed)
        self._launch_worker(worker, "optimize")

    @Slot(int, int, str)
    def _on_run_progress(self, done: int, total: int, name: str) -> None:
        self._progress_bar.set_progress(
            done / max(1, total), animate=True, duration=160
        )
        keys = [algo.key for algo in T.ALGOS]
        if name not in keys:
            return
        finished = done > keys.index(name)
        vessel_card = self._algo_cards[name]
        if finished:
            vessel_card.show_busy("Xong", "", 1.0, active=False)
        else:
            vessel_card.show_busy("Đang giải…", "", 0.5)
            self._set_status(f"{T.algo_short(name)} ({done + 1}/{total})")

    @Slot(str)
    def _on_opt_failed(self, err: str) -> None:
        self._progress_bar.set_running(False)
        self._progress_bar.set_progress(0.0, animate=False)
        self._restore_summary()
        self._set_status(f"Không xếp được playlist: {err}")

    @Slot(dict, dict, set, int)
    def _on_optimization_completed(
        self,
        results: dict[str, OptimizationResult],
        scores_by_uri: dict[str, float],
        boosted_uris: set[str],
        capacity_sec: int,
    ) -> None:
        self._progress_bar.set_running(False)
        if not results:
            self._progress_bar.set_progress(0.0, animate=False)
            self._restore_summary()
            return

        self._progress_bar.complete_with_pulse()
        self._results = results
        self._scores_by_uri = scores_by_uri
        self._boosted_uris = boosted_uris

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
            name: lvl for name, lvl in zip(ranked_keys, (0.80, 0.56, 0.36))
        }
        for algo in T.ALGOS:
            self._render_result_card(algo.key, winner=(algo.key == winner_name))
        self._select_algorithm_view(winner_name)

    def _render_result_card(self, algo_key: str, winner: bool) -> None:
        vessel_card = self._algo_cards[algo_key]
        result = self._results.get(algo_key)
        if result is None:
            headline, meta = _STANDBY_SPECS[algo_key]
            vessel_card.show_standby(headline, meta, "Bị dừng trước khi chạy")
            return
        rank_fill = getattr(self, "_rank_fills", {}).get(algo_key, 0.55)
        vessel_card.show_result(
            result.best_value,
            formatter=lambda v: f"{v:,.1f} điểm",
            meta=(
                f"{result.selected_count} bài · "
                f"{format_duration_mmss(result.total_weight)} / "
                f"{format_duration_mmss(result.capacity)}"
            ),
            detail=f"Lấp đầy {result.utilization_pct:.2f}% · {result.runtime_ms:,.0f} ms",
            fill=rank_fill,
            winner=winner,
        )

    @Slot(str)
    def _select_algorithm_view(self, algorithm_name: str) -> None:
        result = self._results.get(algorithm_name)
        if result is None:
            return

        self._active_algorithm = algorithm_name
        for name, vessel_card in self._algo_cards.items():
            vessel_card.set_selected(name == algorithm_name)

        selected = [
            self._tracks[idx]
            for idx, bit in enumerate(result.best_solution)
            if bit and idx < len(self._tracks)
        ]
        selected.sort(
            key=lambda tr: self._scores_by_uri.get(tr.track_uri, 0.0),
            reverse=True,
        )
        self._selected_tracks = selected

        name = T.algo_label(algorithm_name)
        self._tracklist_title.setText(
            f"{name} · {len(selected)} bài · "
            f"{format_duration_mmss(result.total_weight)} / {format_duration_mmss(result.capacity)} "
            f"({result.utilization_pct:.1f}%)"
        )
        self._set_status("")

        self._populate_track_table()
        self._apply_track_filter()
        self._sync_secondary_buttons()
        self.state_changed.emit()

    def _restore_summary(self) -> None:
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
        return self._selected_tracks if self._results else self._tracks

    def _populate_track_table(self) -> None:
        tracks = self._displayed_tracks()
        self._table.animate_winner_row(-1)
        self._table.setRowCount(len(tracks))
        self._table.horizontalHeaderItem(5).setText(
            "Điểm" if self._results else "Phổ biến"
        )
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
            raw_date = track.added_at.strip()
            year = raw_date[:4] if raw_date[:4].isdigit() else "—"
            last = (
                (f"★ {score:.1f}" if boosted else f"{score:.1f}")
                if self._results
                else str(track.popularity)
            )
            cells = (
                (str(row + 1), mono, muted, left),
                (track.name, title_font, None, left),
                (track.artists, body_font, muted, left),
                (year, mono, muted, right),
                (track.duration_formatted, mono, None, right),
                (last, mono_bold, accent if (self._results and boosted) else None, right),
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
        self._count_pill.setText(f"{visible}/{total}" if query else f"{total} bài")
        if visible:
            self._tracklist_stack.setCurrentWidget(self._table)
        elif tracks or self._results:
            self._tracklist_empty.setText(
                f"Không có bài nào khớp “{self._search_input.text().strip()}”."
                if query
                else "Không bài nào vừa thời lượng này. Thử tăng thời lượng."
            )
            self._tracklist_stack.setCurrentWidget(self._tracklist_empty)

    # ── Export & publish ────────────────────────────────────────────────
    @Slot()
    def export_tracklist(self) -> None:
        if not self._selected_tracks:
            return
        minutes = self._results[self._active_algorithm].capacity // 60
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất playlist ra CSV",
            f"spotify_timebox_{minutes}m.csv",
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
    def prompt_create_playlist(self) -> None:
        if self.is_busy():
            if self._busy_mode == "create":
                self.cancel_active_task()
            return
        if not self._selected_tracks:
            return
        if not is_spotify_configured() and not self._open_spotify_setup():
            return
        minutes = self._results[self._active_algorithm].capacity // 60
        default_title = f"Time-Box {minutes} phút · {T.algo_short(self._active_algorithm)}"
        dialog = _CreatePlaylistDialog(
            default_title=default_title,
            track_count=len(self._selected_tracks),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        playlist_title = dialog.playlist_title or default_title
        description = f"KnapSpot · {minutes} phút"
        track_uris = [track.track_uri for track in self._selected_tracks]

        self._set_status(f"Đang tạo playlist “{playlist_title}” (bấm Hủy để ngắt)…")
        self._cancel_event = Event()
        worker = _CreatePlaylistWorker(
            playlist_name=playlist_title,
            description=description,
            track_uris=track_uris,
            public=dialog.is_public,
            cancel_event=self._cancel_event,
        )
        worker.completed.connect(self._on_playlist_created)
        worker.failed.connect(self._set_status)
        self._launch_worker(worker, "create")

    @Slot(str)
    def _on_playlist_created(self, url: str) -> None:
        self._set_status(f"Đã lưu playlist: {url}")
        self.toast_requested.emit("Đã tạo playlist trên Spotify thành công!", "accent")

    def shutdown_workers(self) -> None:
        if self._active_thread is not None:
            self._shutdown_requested = True
            self._set_status("Đang dừng tác vụ để đóng ứng dụng…")
            self._cancel_event.set()

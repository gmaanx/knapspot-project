"""Design tokens for MetaKnapsack Studio.

Dual high-contrast Bento studio palettes sharing a cohesive botanical-emerald system:
- Workspace 0 (Benchmark Lab): High-Contrast Pitch Obsidian + Electric Botanical Lime
- Workspace 1 (Spotify Time-Boxer): Soft Architectural Alabaster + Pure White Bento Cards + Botanical Green
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPointF
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget


@dataclass(frozen=True)
class WorkspacePalette:
    index: int
    key: str
    is_dark: bool
    bg_top: str
    bg_bottom: str
    surface: str
    surface_raised: str
    sunken: str
    line: str
    line_strong: str
    text: str
    text_soft: str
    muted: str
    faint: str
    accent: str
    accent_rgb: tuple[int, int, int]
    accent_ink: str
    accent_text: str
    hero_grad_top: str
    hero_grad_bottom: str
    hero_border: str
    cta_invert_bg: str
    cta_invert_fg: str
    row_hover_fg: str
    slider_thumb: str
    slider_ring: str


PALETTES: dict[int, WorkspacePalette] = {
    # Tab 0 — Đối sánh thuật toán: High-Contrast Pitch Obsidian + Electric Botanical Lime
    0: WorkspacePalette(
        index=0,
        key="dark_green",
        is_dark=True,
        bg_top="#050806",
        bg_bottom="#030504",
        surface="#141D18",
        surface_raised="#1F2C24",
        sunken="#0B100D",
        line="#293A30",
        line_strong="#3D5446",
        text="#F8FCF9",
        text_soft="#D5E4D8",
        muted="#95AB9B",
        faint="#697E6F",
        accent="#B2F650",
        accent_rgb=(178, 246, 80),
        accent_ink="#091504",
        accent_text="#B2F650",
        hero_grad_top="#1E3822",
        hero_grad_bottom="#142318",
        hero_border="#7ED92E",
        cta_invert_bg="#18241C",
        cta_invert_fg="#B2F650",
        row_hover_fg="#FFFFFF",
        slider_thumb="#F8FCF9",
        slider_ring="#141D18",
    ),
    # Tab 1 — Spotify Time-Boxer: Soft Alabaster Canvas + Pure White Bento Cards + Botanical Green
    1: WorkspacePalette(
        index=1,
        key="light_green",
        is_dark=False,
        bg_top="#ECEFEA",
        bg_bottom="#E5EAE3",
        surface="#FFFFFF",
        surface_raised="#E4ECE1",
        sunken="#F2F6F0",
        line="#DCE4D9",
        line_strong="#C2D0BE",
        text="#0F1711",
        text_soft="#2A382E",
        muted="#5A6B5E",
        faint="#839487",
        accent="#90DE2F",
        accent_rgb=(144, 222, 47),
        accent_ink="#0B1705",
        accent_text="#2B6906",
        hero_grad_top="#E9F9D6",
        hero_grad_bottom="#F7FDF0",
        hero_border="#72C41B",
        cta_invert_bg="#121B14",
        cta_invert_fg="#B2F650",
        row_hover_fg="#08100A",
        slider_thumb="#121B14",
        slider_ring="#FFFFFF",
    ),
}

ACTIVE_WORKSPACE: int = 0

# ── Active Colour Globals (reflect the current window chrome workspace) ──
BG_TOP = PALETTES[0].bg_top
BG_BOTTOM = PALETTES[0].bg_bottom
SURFACE = PALETTES[0].surface
SURFACE_RAISED = PALETTES[0].surface_raised
SUNKEN = PALETTES[0].sunken
LINE = PALETTES[0].line
LINE_STRONG = PALETTES[0].line_strong

TEXT = PALETTES[0].text
TEXT_SOFT = PALETTES[0].text_soft
MUTED = PALETTES[0].muted
FAINT = PALETTES[0].faint

LIME = PALETTES[0].accent
LIME_RGB = PALETTES[0].accent_rgb
LIME_INK = PALETTES[0].accent_ink
ACCENT_TEXT = PALETTES[0].accent_text

DANGER = "#EF4B46"
WARNING = "#E89B25"

# Cohesive Botanical-Emerald-Teal-Gold algorithm series palette (harmonious on both Dark & White themes!)
HYBRID_LIME = "#9BE836"
TEAL_FIREFLY = "#22B8A6"
EMERALD_SA = "#2ED38A"
GOLD_BEAM = "#E8A825"
LIME_BEAM = GOLD_BEAM

# Backward-compatible aliases
VIOLET = EMERALD_SA
AMBER = GOLD_BEAM
AQUA = TEAL_FIREFLY

# ── Shape & rhythm (Dashboard V14 Bento proportions) ─────────────────────
RADIUS_WINDOW = 18.0
RADIUS_CARD = 18.0
RADIUS_CONTROL = 10.0
SIDEBAR_WIDTH = 332
NAV_RAIL_WIDTH = 56
GUTTER = 14

# ── Motion (Calm, soothing, unhurried fluid timing) ──────────────────────
MS_PRESS = 130
MS_FAST = 200
MS_BASE = 320
MS_SLOW = 680
MS_INK_WIPE = 1160
MS_PORTAL_OPEN = 1080
MS_PORTAL_CLOSE = 880

_QSS_CACHE: dict[int, str] = {}
_TOPBAR_QSS_CACHE: dict[int, str] = {}


def set_workspace_palette(index: int) -> WorkspacePalette:
    """Switch active window-level tokens (`_shell`, `_top_bar`, `_nav_rail`)."""
    global ACTIVE_WORKSPACE, BG_TOP, BG_BOTTOM, SURFACE, SURFACE_RAISED, SUNKEN
    global LINE, LINE_STRONG, TEXT, TEXT_SOFT, MUTED, FAINT
    global LIME, LIME_RGB, LIME_INK, ACCENT_TEXT

    pal = PALETTES.get(index, PALETTES[0])
    ACTIVE_WORKSPACE = pal.index
    BG_TOP = pal.bg_top
    BG_BOTTOM = pal.bg_bottom
    SURFACE = pal.surface
    SURFACE_RAISED = pal.surface_raised
    SUNKEN = pal.sunken
    LINE = pal.line
    LINE_STRONG = pal.line_strong
    TEXT = pal.text
    TEXT_SOFT = pal.text_soft
    MUTED = pal.muted
    FAINT = pal.faint
    LIME = pal.accent
    LIME_RGB = pal.accent_rgb
    LIME_INK = pal.accent_ink
    ACCENT_TEXT = pal.accent_text
    return pal


def bind_widget_palette(
    widget: QWidget, index: int | None, dynamic: bool = False
) -> None:
    """Pin a subtree (`BenchmarkTab`=0, `SpotifyTab`=1) or mark dynamic (`_top_bar`)."""
    if dynamic:
        setattr(widget, "_ws_palette_dynamic", True)
    elif index is not None:
        setattr(widget, "_ws_palette_idx", int(index))


def palette_for(widget: QWidget | None) -> WorkspacePalette:
    """O(1) cached palette lookup for any custom-painted widget."""
    if widget is None:
        return PALETTES[ACTIVE_WORKSPACE]

    cached = getattr(widget, "_cached_ws_pal", None)
    if cached is not None:
        return cached

    cur: QWidget | None = widget
    while cur is not None:
        if getattr(cur, "_ws_palette_dynamic", False):
            return PALETTES[ACTIVE_WORKSPACE]
        idx = getattr(cur, "_ws_palette_idx", None)
        if idx is not None:
            pal = PALETTES.get(int(idx), PALETTES[0])
            setattr(widget, "_cached_ws_pal", pal)
            return pal
        cur = cur.parentWidget()

    return PALETTES[ACTIVE_WORKSPACE]


def apply_app_palette(app: QApplication, index: int = 0) -> None:
    pal = PALETTES.get(index, PALETTES[0])
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(pal.bg_top))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(pal.text))
    palette.setColor(QPalette.ColorRole.Base, QColor(pal.surface))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(pal.surface_raised))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(pal.surface_raised))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(pal.text))
    palette.setColor(QPalette.ColorRole.Text, QColor(pal.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(pal.surface_raised))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(pal.text))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(pal.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(pal.accent_ink))
    app.setPalette(palette)


def _bezier(x1: float, y1: float, x2: float, y2: float) -> QEasingCurve:
    curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
    curve.addCubicBezierSegment(
        QPointF(x1, y1), QPointF(x2, y2), QPointF(1.0, 1.0)
    )
    return curve


def ease_out() -> QEasingCurve:
    return _bezier(0.25, 0.90, 0.32, 1.0)


def ease_in_out() -> QEasingCurve:
    return _bezier(0.65, 0.0, 0.35, 1.0)


def ease_flow() -> QEasingCurve:
    return _bezier(0.36, 0.06, 0.28, 1.0)


def ease_water_rise() -> QEasingCurve:
    return _bezier(0.33, 0.08, 0.24, 1.0)


def ease_ink() -> QEasingCurve:
    """Calm laminar liquid spread across the studio."""
    return _bezier(0.36, 0.07, 0.22, 1.0)


# ── Algorithms ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Algo:
    key: str
    short: str
    label: str
    color: str
    technique: str


ALGOS: tuple[Algo, ...] = (
    Algo("SA + Local Beam", "SA + Beam", "SA + Local Beam", HYBRID_LIME, "Hybrid"),
    Algo("Binary Firefly Algorithm", "Firefly", "Binary Firefly", TEAL_FIREFLY, "Seminar"),
    Algo("Simulated Annealing", "SA đơn lẻ", "Simulated Annealing", EMERALD_SA, "Ablation"),
    Algo("Local Beam Search", "Beam đơn lẻ", "Local Beam Search", GOLD_BEAM, "Ablation"),
)
CORE_ALGO_KEYS: tuple[str, ...] = (
    "SA + Local Beam",
    "Binary Firefly Algorithm",
)
ALGO_BY_KEY: dict[str, Algo] = {algo.key: algo for algo in ALGOS}


def algo_short(key: str) -> str:
    algo = ALGO_BY_KEY.get(key)
    return algo.short if algo else key


def algo_label(key: str) -> str:
    algo = ALGO_BY_KEY.get(key)
    return algo.label if algo else key


def _compile_stylesheet(pal: WorkspacePalette) -> str:
    r, g, b = pal.accent_rgb
    tint_alpha = 0.16 if pal.is_dark else 0.18
    border_alpha = 0.42 if pal.is_dark else 0.52
    tokens: dict[str, str] = {
        "BG": pal.bg_top,
        "SURFACE": pal.surface,
        "SURFACE_RAISED": pal.surface_raised,
        "SUNKEN": pal.sunken,
        "LINE": pal.line,
        "LINE_STRONG": pal.line_strong,
        "TEXT": pal.text,
        "TEXT_SOFT": pal.text_soft,
        "MUTED": pal.muted,
        "FAINT": pal.faint,
        "LIME": pal.accent,
        "LIME_INK": pal.accent_ink,
        "ACCENT_TEXT": pal.accent_text,
        "HERO_TOP": pal.hero_grad_top,
        "HERO_BOTTOM": pal.hero_grad_bottom,
        "HERO_BORDER": pal.hero_border,
        "SLIDER_THUMB": pal.slider_thumb,
        "SLIDER_RING": pal.slider_ring,
        "LIME_TINT_BG": f"rgba({r}, {g}, {b}, {tint_alpha})",
        "LIME_TINT_BORDER": f"rgba({r}, {g}, {b}, {border_alpha})",
        "DANGER": DANGER,
    }
    template = (Path(__file__).resolve().parent / "styles.qss").read_text(
        encoding="utf-8"
    )
    for name, value in tokens.items():
        template = template.replace("{{" + name + "}}", value)
    return template


def get_stylesheet(index: int | None = None) -> str:
    idx = ACTIVE_WORKSPACE if index is None else (index if index in PALETTES else 0)
    if idx not in _QSS_CACHE:
        _QSS_CACHE[idx] = _compile_stylesheet(PALETTES[idx])
    return _QSS_CACHE[idx]


def get_topbar_stylesheet(index: int) -> str:
    idx = index if index in PALETTES else 0
    if idx not in _TOPBAR_QSS_CACHE:
        pal = PALETTES[idx]
        _TOPBAR_QSS_CACHE[idx] = (
            f"QFrame#RailPod {{ background-color: {pal.surface};"
            f" border: 1px solid {pal.line}; border-radius: 19px; }}"
            f"QLabel#BrandTitle {{ color: {pal.text}; font-size: 14px; font-weight: 700; background: transparent; }}"
            f"QLabel#StatusChip {{ background: transparent; border: none; padding: 0px;"
            f" color: {pal.muted}; }}"
            f"QLabel#StatusChip[busy=\"true\"] {{ color: {pal.accent_text}; }}"
        )
    return _TOPBAR_QSS_CACHE[idx]


def build_stylesheet() -> str:
    return get_stylesheet(ACTIVE_WORKSPACE)

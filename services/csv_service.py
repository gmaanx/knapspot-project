from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re

from core.knapsack import KnapsackItem, KnapsackProblem
from services.benchmark import BenchmarkSuiteResult

ARTIST_BOOST_POINTS = 30.0
_YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass(frozen=True)
class TrackRecord:
    track_uri: str
    name: str
    artists: str
    album: str
    duration_ms: int
    popularity: int
    added_at: str

    @property
    def duration_sec(self) -> int:
        return max(1, round(self.duration_ms / 1000))

    @property
    def duration_formatted(self) -> str:
        return format_duration_mmss(self.duration_sec)


def extract_track_year(track: TrackRecord | str) -> int | None:
    raw = track.added_at if isinstance(track, TrackRecord) else str(track)
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 4 and text[:4].isdigit():
        yr = int(text[:4])
        if 1900 <= yr <= 2100:
            return yr
    match = _YEAR_PATTERN.search(text)
    if match:
        return int(match.group(1))
    return None


def playlist_year_bounds(tracks: list[TrackRecord]) -> tuple[int, int, bool]:
    years = [yr for tr in tracks if (yr := extract_track_year(tr)) is not None]
    if not years:
        cur = datetime.now().year
        return cur, cur, False
    return min(years), max(years), True


def format_duration_mmss(seconds: int) -> str:
    safe_seconds = max(0, int(seconds))
    minutes, secs = divmod(safe_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def format_duration_long(seconds: int) -> str:
    safe_seconds = max(0, int(seconds))
    hours, remainder = divmod(safe_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s"


def _normalize_header(header: str) -> str:
    return "".join(ch for ch in header.strip().lower() if ch.isalnum())


def _extract_field(
    row: dict[str, str],
    header_map: dict[str, str],
    candidates: tuple[str, ...],
    default: str = "",
) -> str:
    for candidate in candidates:
        key = header_map.get(candidate)
        if key is not None:
            raw = row.get(key)
            if raw is not None and raw.strip() != "":
                return raw.strip()
    return default


def _parse_int(raw: str, default: int = 0) -> int:
    try:
        return int(float(raw.strip()))
    except (ValueError, AttributeError):
        return default


def _parse_timestamp(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            if fmt is None:
                dt = datetime.fromisoformat(normalized)
            else:
                dt = datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def load_tracks_from_csv(file_path: str | Path) -> list[TrackRecord]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    tracks: list[TrackRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")

        header_map = {
            _normalize_header(name): name
            for name in reader.fieldnames
            if name
        }

        for row_idx, row in enumerate(reader, start=1):
            name = _extract_field(
                row,
                header_map,
                ("trackname", "name", "title", "song"),
            )
            if not name:
                continue

            artists_raw = _extract_field(
                row,
                header_map,
                ("artistnames", "artistname", "artists", "artist"),
                default="Unknown Artist",
            )
            artists = ", ".join(
                part.strip()
                for part in artists_raw.replace(";", ",").split(",")
                if part.strip()
            ) or "Unknown Artist"

            album = _extract_field(
                row,
                header_map,
                ("albumname", "album"),
                default="",
            )

            duration_ms = _parse_int(
                _extract_field(
                    row,
                    header_map,
                    ("durationms", "trackdurationms", "duration"),
                    default="0",
                ),
                default=0,
            )
            if duration_ms <= 0:
                duration_sec = _parse_int(
                    _extract_field(
                        row,
                        header_map,
                        ("durationsec", "durationseconds", "seconds"),
                        default="0",
                    ),
                    default=0,
                )
                duration_ms = duration_sec * 1000
            if duration_ms <= 0:
                continue

            popularity = max(
                0,
                min(
                    100,
                    _parse_int(
                        _extract_field(
                            row,
                            header_map,
                            ("popularity", "trackpopularity"),
                            default="50",
                        ),
                        default=50,
                    ),
                ),
            )

            added_at = _extract_field(
                row,
                header_map,
                (
                    "releasedate",
                    "albumreleasedate",
                    "releaseyear",
                    "year",
                    "addedat",
                    "dateadded",
                    "added",
                ),
                default="",
            )

            uri = _extract_field(
                row,
                header_map,
                ("trackuri", "uri", "spotifyuri", "id"),
                default=f"local:track:{row_idx:05d}",
            )

            tracks.append(
                TrackRecord(
                    track_uri=uri,
                    name=name,
                    artists=artists,
                    album=album,
                    duration_ms=duration_ms,
                    popularity=popularity,
                    added_at=added_at,
                )
            )

    if not tracks:
        raise ValueError("No valid tracks could be parsed from the CSV file.")

    return tracks


def _parse_boost_terms(boost_artist_query: str) -> list[str]:
    return [
        term.strip().lower()
        for term in boost_artist_query.split(",")
        if term.strip()
    ]


def extract_primary_artist_groups(tracks: list[TrackRecord]) -> list[int]:
    """Ánh xạ nghệ sĩ chính của từng bài hát sang mã nhóm nguyên để tính hàm mục tiêu phi tuyến theo nhóm."""
    artist_to_gid: dict[str, int] = {}
    group_ids: list[int] = []
    for track in tracks:
        primary = (track.artists.split(",")[0].strip().lower() or "unknown artist")
        gid = artist_to_gid.get(primary)
        if gid is None:
            gid = len(artist_to_gid)
            artist_to_gid[primary] = gid
        group_ids.append(gid)
    return group_ids


def build_spotify_knapsack(
    tracks: list[TrackRecord],
    target_minutes: int,
    popularity_weight: float,
    recency_weight: float,
    prefer_newer: bool = True,
    boost_artist_query: str = "",
    dataset_label: str = "Spotify Playlist",
    target_year: int | None = None,
    artist_diversity_decay: float = 1.0,
    max_tracks_per_artist: int | None = None,
) -> tuple[KnapsackProblem, dict[str, float], set[str]]:
    years = [extract_track_year(track) for track in tracks]
    valid_years = [yr for yr in years if yr is not None]
    min_yr = min(valid_years) if valid_years else 0
    max_yr = max(valid_years) if valid_years else 0
    yr_span = max_yr - min_yr

    timestamps = [_parse_timestamp(track.added_at) for track in tracks]
    valid_ts = [ts for ts in timestamps if ts is not None]
    min_ts = min(valid_ts) if valid_ts else 0.0
    max_ts = max(valid_ts) if valid_ts else 0.0
    ts_span = max_ts - min_ts

    boost_terms = _parse_boost_terms(boost_artist_query)
    pop_w = max(0.0, float(popularity_weight))
    rec_w = max(0.0, float(recency_weight))
    weight_sum = pop_w + rec_w

    items: list[KnapsackItem] = []
    scores_by_uri: dict[str, float] = {}
    boosted_uris: set[str] = set()

    for idx, (track, yr, ts) in enumerate(zip(tracks, years, timestamps)):
        pop_score = float(track.popularity)

        if target_year is not None and valid_years:
            if yr is None:
                rec_score = 50.0
            elif yr_span > 0:
                dist_ratio = min(1.0, abs(yr - int(target_year)) / float(yr_span))
                rec_score = (1.0 - dist_ratio) * 100.0
            else:
                rec_score = 100.0
        elif ts is not None and ts_span > 0.0:
            normalized_recency = ((ts - min_ts) / ts_span) * 100.0
            rec_score = (
                normalized_recency
                if prefer_newer
                else (100.0 - normalized_recency)
            )
        elif yr is not None and yr_span > 0:
            norm_yr = ((yr - min_yr) / float(yr_span)) * 100.0
            rec_score = norm_yr if prefer_newer else (100.0 - norm_yr)
        else:
            rec_score = 50.0

        if weight_sum > 1e-6:
            base_score = (pop_w * pop_score + rec_w * rec_score) / weight_sum
        else:
            base_score = 50.0

        artists_lower = track.artists.lower()
        is_boosted = bool(
            boost_terms and any(term in artists_lower for term in boost_terms)
        )
        final_score = round(
            max(1.0, base_score + (ARTIST_BOOST_POINTS if is_boosted else 0.0)),
            2,
        )

        item_key = f"{track.track_uri}#{idx}"
        scores_by_uri[track.track_uri] = final_score
        if is_boosted:
            boosted_uris.add(track.track_uri)

        items.append(
            KnapsackItem(
                id=item_key,
                name=f"{track.name} — {track.artists}",
                weight=track.duration_sec,
                value=final_score,
            )
        )

    capacity_sec = max(60, int(target_minutes) * 60)
    use_nonlinear_groups = (
        float(artist_diversity_decay) < 1.0 - 1e-9
        or max_tracks_per_artist is not None
    )
    group_ids = extract_primary_artist_groups(tracks) if use_nonlinear_groups else None
    problem = KnapsackProblem(
        items=items,
        capacity=capacity_sec,
        name=f"{dataset_label} ({target_minutes}m budget)",
        group_ids=group_ids,
        group_decay=float(artist_diversity_decay),
        max_per_group=max_tracks_per_artist,
    )
    return problem, scores_by_uri, boosted_uris


def export_benchmark_results_csv(
    file_path: str | Path,
    suite: BenchmarkSuiteResult,
) -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    oracle = suite.oracle
    oracle_ref = f"{oracle.reference_value:.2f}" if oracle is not None else ""
    oracle_method = oracle.method if oracle is not None else ""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Dataset",
                "Items (N)",
                "Capacity (W)",
                "Independent Runs",
                "Iso-NFE Budget",
                "Oracle Method",
                "Oracle Reference (OPT/LP)",
                "Algorithm",
                "Best Value",
                "Mean Value",
                "Worst Value",
                "Std Dev",
                "Best Gap (%)",
                "Mean Gap (%)",
                "Avg NFE",
                "Wilcoxon p-value",
                "VIKOR Compromise Q",
                "Mean Utilization (%)",
                "Best Utilization (%)",
                "Avg Runtime (ms)",
                "Winner",
            ]
        )
        for summary in suite.summaries:
            p_str = (
                "—"
                if summary.wilcoxon_p_vs_winner is None
                else f"{summary.wilcoxon_p_vs_winner:.4f}"
            )
            writer.writerow(
                [
                    suite.dataset_name,
                    suite.item_count,
                    suite.capacity,
                    suite.num_runs,
                    suite.iso_nfe_budget or "Default",
                    oracle_method,
                    oracle_ref,
                    summary.algorithm,
                    f"{summary.best_value:.2f}",
                    f"{summary.mean_value:.2f}",
                    f"{summary.worst_value:.2f}",
                    f"{summary.std_dev:.2f}",
                    f"{summary.best_gap_pct:.3f}",
                    f"{summary.mean_gap_pct:.3f}",
                    f"{summary.avg_nfe:.0f}",
                    p_str,
                    f"{summary.vikor_q:.4f}",
                    f"{summary.mean_utilization_pct:.2f}",
                    f"{summary.best_utilization_pct:.2f}",
                    f"{summary.avg_runtime_ms:.2f}",
                    "YES" if summary.is_winner else "NO",
                ]
            )
    return path


def export_tracklist_csv(
    file_path: str | Path,
    tracks: list[TrackRecord],
    scores_by_uri: dict[str, float],
    boosted_uris: set[str],
    algorithm_name: str,
    target_minutes: int,
) -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Order",
                "Track Name",
                "Artist Name(s)",
                "Album Name",
                "Duration (mm:ss)",
                "Duration (ms)",
                "Popularity",
                "Added At",
                "Priority Score",
                "Artist Boosted",
                "Track URI",
                "Optimizer",
                "Target Minutes",
            ]
        )
        for idx, track in enumerate(tracks, start=1):
            writer.writerow(
                [
                    idx,
                    track.name,
                    track.artists,
                    track.album,
                    track.duration_formatted,
                    track.duration_ms,
                    track.popularity,
                    track.added_at,
                    f"{scores_by_uri.get(track.track_uri, 0.0):.2f}",
                    "YES" if track.track_uri in boosted_uris else "NO",
                    track.track_uri,
                    algorithm_name,
                    target_minutes,
                ]
            )
    return path


def export_episodes_csv(
    file_path: str | Path,
    episodes_tracks: list[tuple[int, list[TrackRecord]]],
    scores_by_uri: dict[str, float],
    boosted_uris: set[str],
    algorithm_name: str,
    target_minutes: int,
) -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Episode",
                "Order In Episode",
                "Track Name",
                "Artist Name(s)",
                "Album Name",
                "Release Year",
                "Duration (mm:ss)",
                "Duration (ms)",
                "Popularity",
                "Priority Score",
                "Artist Boosted",
                "Track URI",
                "Optimizer",
                "Target Minutes",
            ]
        )
        for ep_num, ep_tracks in episodes_tracks:
            for idx, track in enumerate(ep_tracks, start=1):
                yr = extract_track_year(track)
                writer.writerow(
                    [
                        f"Phần {ep_num}",
                        idx,
                        track.name,
                        track.artists,
                        track.album,
                        yr if yr is not None else "",
                        track.duration_formatted,
                        track.duration_ms,
                        track.popularity,
                        f"{scores_by_uri.get(track.track_uri, 0.0):.2f}",
                        "YES" if track.track_uri in boosted_uris else "NO",
                        track.track_uri,
                        algorithm_name,
                        target_minutes,
                    ]
                )
    return path

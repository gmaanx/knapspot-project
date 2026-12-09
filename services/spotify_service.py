from __future__ import annotations

import os
from pathlib import Path
import re
import secrets
from threading import Event
from time import monotonic
from typing import Callable

from dotenv import dotenv_values, set_key
import spotipy
from spotipy.cache_handler import CacheFileHandler
from spotipy.exceptions import SpotifyException, SpotifyOauthError
from spotipy.oauth2 import SpotifyPKCE, start_local_http_server

from services.csv_service import TrackRecord

FetchProgressCallback = Callable[[int, int], None]

_PLAYLIST_URL_PATTERN = re.compile(
    r"(?:playlist[/:])([A-Za-z0-9]{15,30})"
)
_RAW_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{15,30}$")
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_CLIENT_ID = re.compile(r"^[0-9a-fA-F]{32}$")
_DEFAULT_REDIRECT = "http://127.0.0.1:8888/callback"
_READ_SCOPE = "playlist-read-private playlist-read-collaborative"
_LOGIN_HELP = "Đăng nhập chưa hoàn tất. Kiểm tra Client ID (32 ký tự 0–9, a–f) và Redirect URI trên Spotify Dashboard."


class SpotifyConfigError(RuntimeError):
    pass


class SpotifyServiceError(RuntimeError):
    pass


def spotify_client_id() -> str:
    env_val = (os.getenv("SPOTIPY_CLIENT_ID") or "").strip()
    if _CLIENT_ID.fullmatch(env_val):
        return env_val.lower()

    file_val = (dotenv_values(_ENV_PATH).get("SPOTIPY_CLIENT_ID") or "").strip()
    if _CLIENT_ID.fullmatch(file_val):
        return file_val.lower()

    # Auto-purge invalid/corrupted keys (such as Soloist spak_ suffixes) from .env
    if file_val and _ENV_PATH.exists():
        try:
            set_key(str(_ENV_PATH), "SPOTIPY_CLIENT_ID", "", quote_mode="never")
        except OSError:
            pass
    return ""


def is_spotify_configured() -> bool:
    return bool(spotify_client_id())


def clear_spotify_credentials() -> None:
    if _ENV_PATH.exists():
        try:
            set_key(str(_ENV_PATH), "SPOTIPY_CLIENT_ID", "", quote_mode="never")
        except OSError:
            pass
    parent = _ENV_PATH.parent
    for cache_file in parent.glob(".cache-spotipy-*"):
        try:
            cache_file.unlink()
        except OSError:
            pass


def save_spotify_client_id(value: str) -> None:
    cleaned = value.strip()
    if cleaned.lower().startswith("spak_"):
        raise SpotifyConfigError(
            "Mã spak_… là khóa thiết bị, không phải Client ID. Vào Settings của App để chép Client ID (32 ký tự 0–9, a–f)."
        )
    if not _CLIENT_ID.fullmatch(cleaned):
        raise SpotifyConfigError(
            "Client ID không hợp lệ. Chỉ gồm đúng 32 ký tự hệ hex (0–9 và a–f) trong mục Settings của App."
        )
    cleaned_lower = cleaned.lower()
    env_id = os.getenv("SPOTIPY_CLIENT_ID", "").strip()
    if _CLIENT_ID.fullmatch(env_id) and env_id.lower() != cleaned_lower:
        raise SpotifyConfigError("Hãy đổi SPOTIPY_CLIENT_ID trong biến môi trường đang dùng.")
    set_key(str(_ENV_PATH), "SPOTIPY_CLIENT_ID", cleaned_lower, quote_mode="never")


def spotify_redirect_uri() -> str:
    value = os.getenv("SPOTIPY_REDIRECT_URI") or dotenv_values(_ENV_PATH).get("SPOTIPY_REDIRECT_URI")
    return (value or "").strip() or _DEFAULT_REDIRECT


def extract_playlist_id(playlist_input: str) -> str:
    cleaned = playlist_input.strip()
    if not cleaned:
        raise SpotifyServiceError("Nhập đường dẫn hoặc URI của playlist Spotify.")

    match = _PLAYLIST_URL_PATTERN.search(cleaned)
    if match:
        return match.group(1)

    if _RAW_ID_PATTERN.match(cleaned):
        return cleaned

    raise SpotifyServiceError(
        "Hãy dán đường dẫn open.spotify.com/playlist/… từ mục Chia sẻ của playlist."
    )


class _DesktopPKCE(SpotifyPKCE):
    """Wait for the browser callback while allowing the worker to shut down."""

    def __init__(self, cancel_event: Event | None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._cancel_event = cancel_event

    def _get_auth_response_local_server(self, redirect_port: int) -> str:
        deadline = monotonic() + 90
        try:
            server_ctx = start_local_http_server(redirect_port)
        except OSError as exc:
            raise SpotifyServiceError(
                f"Cổng {redirect_port} đang bận bởi phiên đăng nhập trước. Hãy thử lại sau vài giây."
            ) from exc

        with server_ctx as server:
            server.timeout = 0.12
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise SpotifyServiceError("Đã hủy đăng nhập Spotify.")
            self._open_auth_url()
            while server.auth_code is None and server.error is None:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    raise SpotifyServiceError("Đã hủy đăng nhập Spotify.")
                if monotonic() >= deadline:
                    raise SpotifyServiceError("Hết thời gian chờ đăng nhập. Hãy bấm Tải để thử lại.")
                server.handle_request()
            if server.error or server.state != self.state:
                raise SpotifyServiceError("Đăng nhập Spotify chưa hoàn tất.")
            return server.auth_code


def _create_oauth_client(scope: str, cancel_event: Event | None) -> spotipy.Spotify:
    client_id = spotify_client_id()
    if not client_id:
        raise SpotifyConfigError("Chọn Thiết lập Spotify để thêm Client ID, hoặc nạp 500 bài mẫu.")
    cache_path = _ENV_PATH.with_name(f".cache-spotipy-{client_id}")
    auth = _DesktopPKCE(
        cancel_event,
        client_id=client_id,
        redirect_uri=spotify_redirect_uri(),
        state=secrets.token_urlsafe(32),
        scope=scope,
        cache_handler=CacheFileHandler(cache_path=str(cache_path)),
        requests_timeout=15,
        open_browser=True,
    )
    return spotipy.Spotify(auth_manager=auth, requests_timeout=15)


def _parse_playlist_items(
    raw_items: list[dict],
) -> list[TrackRecord]:
    parsed: list[TrackRecord] = []
    for entry in raw_items:
        if not entry:
            continue
        track = entry.get("item") or entry.get("track")
        if not track or track.get("type", "track") != "track" or track.get("is_local"):
            continue

        uri = str(track.get("uri") or "").strip()
        name = str(track.get("name") or "").strip()
        duration_ms = int(track.get("duration_ms") or 0)
        if not uri or not name or duration_ms <= 0:
            continue

        artists_list = track.get("artists") or []
        artists = ", ".join(
            str(artist.get("name", "")).strip()
            for artist in artists_list
            if artist and artist.get("name")
        ) or "Unknown Artist"

        album_info = track.get("album") or {}
        album = str(album_info.get("name") or "").strip()
        popularity = max(0, min(100, int(track.get("popularity") or 0)))
        release_date = str(album_info.get("release_date") or "").strip()
        added_at = release_date or str(entry.get("added_at") or "").strip()

        parsed.append(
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
    return parsed


def _fetch_paginated_with_client(
    client: spotipy.Spotify,
    playlist_id: str,
    progress_callback: FetchProgressCallback | None,
    cancel_event: Event | None,
) -> tuple[str, list[TrackRecord]]:
    meta = client.playlist(playlist_id, fields="name,tracks.total")
    playlist_name = str(meta.get("name") or f"Spotify Playlist {playlist_id[:8]}")
    meta_total = int((meta.get("tracks") or {}).get("total") or 0)

    tracks: list[TrackRecord] = []
    offset = 0
    page_limit = 100

    while True:
        if cancel_event is not None and cancel_event.is_set():
            break

        page = client.playlist_items(
            playlist_id,
            additional_types=("track",),
            limit=page_limit,
            offset=offset,
        )
        if not page:
            break

        raw_items = page.get("items") or []
        if not raw_items:
            break

        tracks.extend(_parse_playlist_items(raw_items))
        offset += len(raw_items)
        total_known = max(meta_total, int(page.get("total") or 0), len(tracks))

        if progress_callback is not None:
            progress_callback(len(tracks), total_known)

        if not page.get("next") or len(raw_items) < page_limit:
            break

    return playlist_name, tracks


def fetch_playlist_tracks(
    playlist_url: str,
    progress_callback: FetchProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> tuple[str, list[TrackRecord]]:
    playlist_id = extract_playlist_id(playlist_url)

    try:
        client = _create_oauth_client(_READ_SCOPE, cancel_event)
        playlist_name, tracks = _fetch_paginated_with_client(
            client, playlist_id, progress_callback, cancel_event
        )
    except SpotifyException as exc:
        if exc.http_status == 403:
            raise SpotifyServiceError(
                "Spotify từ chối truy cập. Hãy chọn playlist bạn sở hữu hoặc cộng tác "
                "và kiểm tra quyền tài khoản trong Spotify Dashboard."
            ) from exc
        raise SpotifyServiceError(f"Lỗi Spotify ({exc.http_status}): {exc.msg}") from exc
    except SpotifyOauthError as exc:
        raise SpotifyServiceError(_LOGIN_HELP) from exc
    except (SpotifyConfigError, SpotifyServiceError):
        raise
    except Exception as exc:
        raise SpotifyServiceError(f"Không thể tải playlist từ Spotify: {exc}") from exc

    if not tracks:
        raise SpotifyServiceError(
            "Spotify chưa trả về bài hát nào trong playlist này."
        )

    return playlist_name, tracks


def create_spotify_playlist(
    name: str,
    description: str,
    track_uris: list[str],
    public: bool = False,
    cancel_event: Event | None = None,
) -> str:
    valid_uris = [
        uri for uri in track_uris if uri.startswith("spotify:track:")
    ]
    if not valid_uris:
        raise SpotifyServiceError(
            "Danh sách đã chọn cần có ít nhất một URI bài hát Spotify."
        )

    try:
        visibility_scope = "playlist-modify-public" if public else "playlist-modify-private"
        client = _create_oauth_client(f"{_READ_SCOPE} {visibility_scope}", cancel_event)
        created = client.current_user_playlist_create(
            name=name.strip() or "KnapSpot Mix",
            public=public,
            description=description,
        )
        playlist_id = created["id"]
        for offset in range(0, len(valid_uris), 100):
            batch = valid_uris[offset : offset + 100]
            client.playlist_add_items(playlist_id, batch)

        external_urls = created.get("external_urls") or {}
        return str(
            external_urls.get("spotify")
            or f"https://open.spotify.com/playlist/{playlist_id}"
        )
    except (SpotifyConfigError, SpotifyServiceError):
        raise
    except SpotifyOauthError as exc:
        raise SpotifyServiceError(_LOGIN_HELP) from exc
    except SpotifyException as exc:
        raise SpotifyServiceError(
            f"Spotify từ chối tạo playlist ({exc.http_status}): {exc.msg}"
        ) from exc
    except Exception as exc:
        raise SpotifyServiceError(f"Không thể tạo playlist trên Spotify: {exc}") from exc


def create_spotify_playlist_series(
    episodes: list[tuple[str, str, list[str]]],
    public: bool = False,
    progress_callback: FetchProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> list[str]:
    """Create a sequence of disjoint Spotify playlists reusing one OAuth session."""
    cleaned_eps: list[tuple[str, str, list[str]]] = []
    for name, desc, uris in episodes:
        valid = [u for u in uris if u.startswith("spotify:track:")]
        if valid:
            cleaned_eps.append((name, desc, valid))
    if not cleaned_eps:
        raise SpotifyServiceError(
            "Các tập đã chọn cần chứa URI bài hát hợp lệ từ Spotify."
        )

    try:
        visibility_scope = (
            "playlist-modify-public" if public else "playlist-modify-private"
        )
        client = _create_oauth_client(
            f"{_READ_SCOPE} {visibility_scope}", cancel_event
        )
        urls: list[str] = []
        total = len(cleaned_eps)
        for idx, (name, desc, valid_uris) in enumerate(cleaned_eps, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            created = client.current_user_playlist_create(
                name=name.strip() or f"KnapSpot Tập {idx}",
                public=public,
                description=desc,
            )
            playlist_id = created["id"]
            for offset in range(0, len(valid_uris), 100):
                batch = valid_uris[offset : offset + 100]
                client.playlist_add_items(playlist_id, batch)
            ext = created.get("external_urls") or {}
            urls.append(
                str(
                    ext.get("spotify")
                    or f"https://open.spotify.com/playlist/{playlist_id}"
                )
            )
            if progress_callback is not None:
                progress_callback(idx, total)
        return urls
    except (SpotifyConfigError, SpotifyServiceError):
        raise
    except SpotifyOauthError as exc:
        raise SpotifyServiceError(_LOGIN_HELP) from exc
    except SpotifyException as exc:
        raise SpotifyServiceError(
            f"Spotify từ chối tạo chuỗi playlist ({exc.http_status}): {exc.msg}"
        ) from exc
    except Exception as exc:
        raise SpotifyServiceError(
            f"Không thể tạo chuỗi playlist trên Spotify: {exc}"
        ) from exc

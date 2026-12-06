from __future__ import annotations

from PySide6.QtCore import QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLineEdit,
    QWidget,
)

from services.spotify_service import (
    SpotifyConfigError,
    clear_spotify_credentials,
    is_spotify_configured,
    save_spotify_client_id,
    spotify_client_id,
    spotify_redirect_uri,
)
from ui.animations import InvertingPillButton
from ui.widgets.chrome import StudioDialog, label


class SpotifySetupDialog(StudioDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            "Kết nối Spotify",
            "",
            width=460,
            parent=parent,
        )

        dash_row = QHBoxLayout()
        dashboard = InvertingPillButton(
            "Mở Developer Dashboard",
            tone="dark_outline",
            pill_height=30,
            icon_name="link",
            parent=self,
        )
        dashboard.clicked.connect(self._open_dashboard)
        dash_row.addWidget(dashboard)
        dash_row.addStretch(1)
        self.body.addLayout(dash_row)

        redirect_label = label("Redirect URI", "FieldLabel", self)
        self.body.addWidget(redirect_label)

        redirect_row = QHBoxLayout()
        redirect_row.setSpacing(8)
        self._redirect = QLineEdit(spotify_redirect_uri(), self)
        self._redirect.setObjectName("Input")
        self._redirect.setReadOnly(True)
        redirect_label.setBuddy(self._redirect)
        redirect_row.addWidget(self._redirect, 1)

        self._copy = InvertingPillButton(
            "Sao chép", tone="dark_outline", pill_height=32, parent=self
        )
        self._copy.clicked.connect(self._copy_redirect)
        redirect_row.addWidget(self._copy)
        self.body.addLayout(redirect_row)

        client_label = label("Client ID", "FieldLabel", self)
        self.body.addWidget(client_label)

        self._client_id = QLineEdit(spotify_client_id(), self)
        self._client_id.setObjectName("Input")
        self._client_id.setPlaceholderText("32 ký tự 0–9, a–f (ví dụ: 4f8b2c9a1e3d7f0a…)")
        client_label.setBuddy(self._client_id)
        self.body.addWidget(self._client_id)

        self._feedback = label("", "Muted", self)
        self._feedback.setWordWrap(True)
        self._feedback.setVisible(False)
        self.body.addWidget(self._feedback)

        self.disconnected = False
        if is_spotify_configured():
            disconnect_btn = InvertingPillButton(
                "Ngắt kết nối", tone="ghost", pill_height=34, parent=self
            )
            disconnect_btn.clicked.connect(self._disconnect)
            self.footer.insertWidget(0, disconnect_btn)

        cancel = InvertingPillButton(
            "Đóng", tone="dark_outline", pill_height=34, parent=self
        )
        cancel.clicked.connect(self.reject)
        self.footer.addWidget(cancel)

        save = InvertingPillButton(
            "Lưu Client ID", tone="lime", pill_height=34, parent=self
        )
        save.setDefault(True)
        save.clicked.connect(self._save)
        self.footer.addWidget(save)

        self._client_id.setFocus()

    @Slot()
    def _open_dashboard(self) -> None:
        url = "https://developer.spotify.com/dashboard"
        if not QDesktopServices.openUrl(QUrl(url)):
            self._feedback.setText(f"Không mở được trình duyệt: {url}")
            self._feedback.setVisible(True)

    @Slot()
    def _copy_redirect(self) -> None:
        QApplication.clipboard().setText(self._redirect.text())
        self._copy.setText("Đã chép")

    @Slot()
    def _disconnect(self) -> None:
        clear_spotify_credentials()
        self._client_id.clear()
        self.disconnected = True
        self.accept()

    @Slot()
    def _save(self) -> None:
        try:
            save_spotify_client_id(self._client_id.text())
        except SpotifyConfigError as exc:
            self._feedback.setText(str(exc))
            self._feedback.setVisible(True)
            self._client_id.setFocus()
            return
        except OSError:
            self._feedback.setText("Không ghi được tệp .env.")
            self._feedback.setVisible(True)
            return
        self.accept()

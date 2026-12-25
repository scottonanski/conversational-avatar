"""Dark studio Qt theme, semantic state helpers, and custom lightweight widgets for K.A.T.E.

Designed for zero extra VRAM and zero background animation timers: pure retained-mode
QtWidgets styling (QSS + QPalette + minimal QPainter toggle switch) that keeps K.A.T.E.'s
8 ms speaking presentation loop untouched while replacing bare Fusion/GTK chrome.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPalette
from PySide6.QtWidgets import QCheckBox, QStyleFactory

UI_FONT_FAMILY = '"Inter", "Cantarell", "DejaVu Sans", sans-serif'
MONO_FONT_FAMILY = '"JetBrainsMono Nerd Font", "Fira Code", "DejaVu Sans Mono", monospace'

# Cohesive dark obsidian studio palette (designed for dark mode, not inverted light mode)
COLORS = {
    "stage": "#08090C",
    "rail": "#111318",
    "surface": "#0C0E13",
    "input": "#151922",
    "elevated": "#1B202B",
    "elevated_hover": "#232A38",
    "border": "#202633",
    "border_strong": "#2E3647",
    "focus": "#4F8EF7",
    "text": "#EEF1F6",
    "text_secondary": "#98A2B3",
    "text_muted": "#667085",
    "accent": "#3B82F6",
    "accent_hover": "#4F90FA",
    "accent_pressed": "#2563EB",
    "disabled_bg": "#191E28",
    "disabled_text": "#525B6B",
}

STUDIO_QSS = f"""
QMainWindow, QDialog {{
    background-color: {COLORS['rail']};
    color: {COLORS['text']};
    font-family: {UI_FONT_FAMILY};
    font-size: 13px;
}}

QWidget {{
    color: {COLORS['text']};
    font-family: {UI_FONT_FAMILY};
}}

QLabel#avatar-face {{
    background-color: {COLORS['stage']};
    color: {COLORS['text_muted']};
    font-size: 15px;
    font-weight: 500;
}}

QFrame#studio-rail, QWidget#studio-rail {{
    background-color: {COLORS['rail']};
    border-left: 1px solid {COLORS['border']};
}}

QFrame#rail-divider {{
    background-color: {COLORS['border']};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}

QLabel#brand-title {{
    color: {COLORS['text']};
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}

QLabel#backend-badge {{
    background-color: {COLORS['elevated']};
    color: {COLORS['text_secondary']};
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.4px;
}}

QLabel#state-label {{
    color: {COLORS['text']};
    font-size: 12px;
    font-weight: 500;
}}

QLabel#shortcut-hint {{
    color: {COLORS['text_muted']};
    font-size: 11px;
}}

QLabel#section-label {{
    color: {COLORS['text_muted']};
    font-size: 11px;
    font-weight: 600;
}}

QLabel#muted-meta {{
    color: {COLORS['text_muted']};
    font-size: 11px;
}}

QTextEdit#transcript {{
    background-color: {COLORS['surface']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 8px;
    selection-background-color: {COLORS['accent']};
    selection-color: #FFFFFF;
}}

QTextEdit#mind-view {{
    background-color: {COLORS['surface']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    padding: 12px;
    font-family: {MONO_FONT_FAMILY};
    font-size: 12px;
    selection-background-color: {COLORS['accent']};
    selection-color: #FFFFFF;
}}

QLineEdit, QComboBox {{
    background-color: {COLORS['input']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 7px;
    padding: 7px 11px;
    min-height: 20px;
    font-size: 13px;
    selection-background-color: {COLORS['accent']};
}}

QLineEdit:hover, QComboBox:hover {{
    border-color: {COLORS['border_strong']};
}}

QLineEdit:focus, QComboBox:focus {{
    border-color: {COLORS['focus']};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
    width: 28px;
}}

QComboBox::down-arrow {{
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {COLORS['text_secondary']};
}}

QComboBox::down-arrow:hover {{
    border-top-color: {COLORS['text']};
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS['elevated']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border_strong']};
    border-radius: 6px;
    padding: 4px;
    selection-background-color: {COLORS['accent']};
    selection-color: #FFFFFF;
    outline: 0;
}}

QPushButton {{
    background-color: {COLORS['elevated']};
    color: {COLORS['text']};
    border: 1px solid {COLORS['border']};
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {COLORS['elevated_hover']};
    border-color: {COLORS['border_strong']};
}}

QPushButton:pressed {{
    background-color: {COLORS['input']};
}}

QPushButton:disabled {{
    background-color: {COLORS['disabled_bg']};
    color: {COLORS['disabled_text']};
    border-color: {COLORS['border']};
}}

QPushButton#primary-button {{
    background-color: {COLORS['accent']};
    color: #FFFFFF;
    border: 1px solid {COLORS['accent']};
    font-weight: 600;
    padding: 7px 15px;
}}

QPushButton#primary-button:hover {{
    background-color: {COLORS['accent_hover']};
    border-color: {COLORS['accent_hover']};
}}

QPushButton#primary-button:pressed {{
    background-color: {COLORS['accent_pressed']};
    border-color: {COLORS['accent_pressed']};
}}

QPushButton#primary-button:disabled {{
    background-color: {COLORS['disabled_bg']};
    color: {COLORS['disabled_text']};
    border-color: {COLORS['border']};
}}

QPushButton#ghost-button {{
    background-color: transparent;
    color: {COLORS['text_secondary']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11.5px;
    font-weight: 500;
}}

QPushButton#ghost-button:hover {{
    background-color: {COLORS['elevated']};
    color: {COLORS['text']};
    border-color: {COLORS['border_strong']};
}}

QPushButton#ghost-button:pressed {{
    background-color: {COLORS['input']};
}}

QPushButton#ghost-button:disabled {{
    color: {COLORS['disabled_text']};
    border-color: {COLORS['border']};
}}

QCheckBox {{
    color: {COLORS['text_secondary']};
    spacing: 8px;
    font-size: 12.5px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {COLORS['border_strong']};
    background-color: {COLORS['input']};
}}

QCheckBox::indicator:checked {{
    background-color: {COLORS['accent']};
    border-color: {COLORS['accent']};
}}

QFrame#telemetry-panel {{
    background-color: {COLORS['surface']};
    border: 1px solid {COLORS['border']};
    border-radius: 7px;
}}

QLabel#telemetry-text {{
    color: {COLORS['text_muted']};
    font-family: {MONO_FONT_FAMILY};
    font-size: 10.5px;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 4px 1px 4px 1px;
}}

QScrollBar::handle:vertical {{
    background: #28303F;
    border-radius: 3px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: #3A4559;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 1px 4px 1px 4px;
}}

QScrollBar::handle:horizontal {{
    background: #28303F;
    border-radius: 3px;
    min-width: 28px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #3A4559;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}

QMessageBox {{
    background-color: {COLORS['rail']};
}}
"""


def apply_studio_theme(app) -> None:
    """Install K.A.T.E.'s dark studio Fusion palette and stylesheet on a QApplication."""
    if "Fusion" in QStyleFactory.keys():
        app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["rail"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["surface"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["elevated"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["elevated"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(COLORS["elevated"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(COLORS["disabled_text"]))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(COLORS["disabled_text"]))
    app.setPalette(palette)

    font = QFont("Inter", 10)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)
    app.setStyleSheet(STUDIO_QSS)


def state_badge_spec(label: str) -> dict[str, str]:
    """Return human-readable text and semantic dot color for a coordinator state label."""
    key = (label or "").strip().lower()
    if key == "listening":
        return {"text": "Listening", "dot": "#34D399"}
    if "hearing" in key:
        return {"text": "Hearing you", "dot": "#FBBF24"}
    if key in ("thinking", "rendering", "working"):
        return {"text": key.capitalize(), "dot": "#60A5FA"}
    if key == "speaking":
        return {"text": "Speaking", "dot": "#F472B6"}
    if "error" in key or "fail" in key:
        return {"text": label.capitalize(), "dot": "#F87171"}
    text = label.capitalize() if label else "Starting…"
    return {"text": text, "dot": "#94A3B8"}


def format_transcript_html(messages: tuple[tuple[str, str], ...] | list[tuple[str, str]]) -> str:
    """Format K.A.T.E.'s transcript cleanly for Qt's QTextDocument HTML subset."""
    if not messages:
        return (
            '<div style="color:#5E6778; font-size:12px; padding:18px 8px; text-align:center;">'
            'Speak naturally or type below to start talking with K.A.T.E.'
            '</div>'
        )
    blocks: list[str] = []
    for who, text in messages:
        role = (who or "").strip().lower()
        safe = escape(text or "").replace("\n", "<br>")
        if role == "sys":
            blocks.append(
                f'<div style="color:#667085; font-size:11px; margin:4px 2px 6px 2px;">{safe}</div>'
            )
        elif role == "you":
            blocks.append(
                '<table width="100%" cellspacing="0" cellpadding="0" style="margin:0 0 8px 0;">'
                '<tr><td style="background-color:#172235; border-left:2px solid #3B82F6; padding:8px 10px;">'
                '<div style="color:#7DD3FC; font-size:10px; font-weight:600; margin-bottom:3px;">YOU</div>'
                f'<div style="color:#F1F5F9; font-size:13px; line-height:1.4;">{safe}</div>'
                '</td></tr></table>'
            )
        else:
            speaker = "K.A.T.E." if role in ("kate", "k.a.t.e.", "pmm", "assistant") else escape(who.upper())
            blocks.append(
                '<table width="100%" cellspacing="0" cellpadding="0" style="margin:0 0 8px 0;">'
                '<tr><td style="background-color:#161A22; border-left:2px solid #475569; padding:8px 10px;">'
                f'<div style="color:#CBD5E1; font-size:10px; font-weight:600; margin-bottom:3px;">{speaker}</div>'
                f'<div style="color:#EEF1F6; font-size:13px; line-height:1.4;">{safe}</div>'
                '</td></tr></table>'
            )
    return "".join(blocks)


class ToggleSwitch(QCheckBox):
    """Lightweight QPainter toggle switch preserving full QCheckBox API and keyboard focus."""

    _TRACK_W = 32
    _TRACK_H = 18
    _GAP = 9

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        w = self._TRACK_W + (self._GAP + text_w if text_w else 0) + 4
        h = max(self._TRACK_H + 6, fm.height() + 6)
        return QSize(w, h)

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            h = self.height()
            ty = (h - self._TRACK_H) / 2.0
            track = QRectF(0.5, ty, self._TRACK_W, self._TRACK_H)

            checked = self.isChecked()
            enabled = self.isEnabled()
            if not enabled:
                track_color = QColor(COLORS["disabled_bg"])
                thumb_color = QColor(COLORS["disabled_text"])
            elif checked:
                track_color = QColor(COLORS["accent_hover"] if self.underMouse() else COLORS["accent"])
                thumb_color = QColor("#FFFFFF")
            else:
                track_color = QColor("#2D3545" if self.underMouse() else "#232936")
                thumb_color = QColor("#98A2B3")

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(track_color)
            painter.drawRoundedRect(track, self._TRACK_H / 2.0, self._TRACK_H / 2.0)

            knob_d = self._TRACK_H - 4.0
            kx = (self._TRACK_W - knob_d - 2.0) if checked else 2.5
            painter.setBrush(thumb_color)
            painter.drawEllipse(QRectF(kx, ty + 2.0, knob_d, knob_d))

            if self.text():
                painter.setPen(QColor(COLORS["text"] if checked and enabled else COLORS["text_secondary"]))
                text_rect = QRectF(self._TRACK_W + self._GAP, 0, self.width() - self._TRACK_W - self._GAP, h)
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        finally:
            painter.end()

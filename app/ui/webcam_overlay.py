"""Compact bottom-right webcam picture-in-picture self-view overlay for Qt."""
from __future__ import annotations

from pathlib import Path

from app.vision.preview_shm import PreviewFrameReader


def pip_rect(
    container_w: int,
    container_h: int,
    *,
    aspect: float = 4.0 / 3.0,
    margin: int = 14,
) -> tuple[int, int, int, int]:
    """Compute a compact (x, y, w, h) bottom-right PiP box clear of Kate's face."""
    if container_w < 160 or container_h < 160 or aspect <= 0.0:
        return (0, 0, 0, 0)
    short_side = min(container_w, container_h)
    w = max(96, min(176, int(round(short_side * 0.22))))
    max_w = max(96, int(container_w * 0.23))
    w = min(w, max_w)
    h = max(72, int(round(w / aspect)))
    max_h = max(72, int(container_h * 0.23))
    if h > max_h:
        h = max_h
        w = max(96, int(round(h * aspect)))
    x = container_w - margin - w
    y = container_h - margin - h
    if x < 0 or y < 0:
        return (0, 0, 0, 0)
    return (x, y, w, h)


def preview_pixmap_from_rgb(rgb, target_w: int, target_h: int):
    """Wrap a pre-cropped, pre-mirrored RGB24 numpy array into a scaled QPixmap."""
    if rgb is None or target_w <= 0 or target_h <= 0:
        return None
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPixmap

    h, w, _ = rgb.shape
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    scaled = image.scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    return QPixmap.fromImage(scaled)


def prepare_webcam_pixmap(
    jpeg_path: Path,
    target_w: int,
    target_h: int,
    *,
    mirror: bool = True,
):
    """Load, cover-crop, horizontally mirror, and scale a webcam JPEG into a QPixmap."""
    if target_w <= 0 or target_h <= 0:
        return None
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPixmap

    image = QImage(str(jpeg_path))
    if image.isNull():
        return None

    src_w, src_h = image.width(), image.height()
    if src_w <= 0 or src_h <= 0:
        return None

    target_aspect = target_w / float(target_h)
    src_aspect = src_w / float(src_h)
    if src_aspect > target_aspect + 1e-3:
        crop_w = max(1, int(round(src_h * target_aspect)))
        x0 = (src_w - crop_w) // 2
        image = image.copy(x0, 0, crop_w, src_h)
    elif src_aspect < target_aspect - 1e-3:
        crop_h = max(1, int(round(src_w / target_aspect)))
        y0 = (src_h - crop_h) // 2
        image = image.copy(0, y0, src_w, crop_h)

    if mirror:
        if hasattr(image, "flipped"):
            image = image.flipped(Qt.Orientation.Horizontal)
        else:
            image = image.mirrored(True, False)

    scaled = image.scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    return QPixmap.fromImage(scaled)


def paint_webcam_pip(
    painter,
    container_w: int,
    container_h: int,
    pixmap,
    *,
    margin: int = 14,
    radius: int = 10,
) -> tuple[int, int, int, int] | None:
    """Paint the rounded webcam self-view overlay in the bottom-right corner."""
    if pixmap is None or pixmap.isNull():
        return None
    rect = pip_rect(container_w, container_h, margin=margin)
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None

    from PySide6.QtCore import QRect, QRectF, Qt
    from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Subtle dark drop halo so the PiP separates cleanly over both dark and bright regions.
        shadow_path = QPainterPath()
        shadow_path.addRoundedRect(QRectF(x - 1.5, y - 1.0, w + 3.0, h + 3.0), radius + 1.5, radius + 1.5)
        painter.fillPath(shadow_path, QColor(0, 0, 0, 150))

        # Clip to rounded rect and paint the mirrored webcam frame.
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(x, y, w, h), radius, radius)
        painter.save()
        painter.setClipPath(clip_path)
        painter.drawPixmap(QRect(x, y, w, h), pixmap)
        painter.restore()

        # Crisp translucent rim border.
        painter.setPen(QPen(QColor(255, 255, 255, 115), 1.25))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(x + 0.5, y + 0.5, w - 1.0, h - 1.0), radius, radius)

        # Tiny live-camera indicator dot in the PiP's top-left corner.
        dot_x, dot_y, dot_d = x + 8.0, y + 8.0, 6.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 140))
        painter.drawEllipse(QRectF(dot_x - 1.5, dot_y - 1.5, dot_d + 3.0, dot_d + 3.0))
        painter.setBrush(QColor(74, 222, 128, 235))
        painter.drawEllipse(QRectF(dot_x, dot_y, dot_d, dot_d))
    finally:
        painter.restore()
    return rect

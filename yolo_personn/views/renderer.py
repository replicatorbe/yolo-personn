"""Image d'une caméra avec les objets détectés."""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from yolo_personn.models.domain import Category, Detection
from yolo_personn.views.labels import label_fr

COLORS = {Category.PERSON: (50, 50, 200), Category.ANIMAL: (20, 110, 190), Category.VEHICLE: (170, 95, 20)}


def render(image: np.ndarray, detections: list[Detection], max_width: int = 960) -> bytes:
    height, width = image.shape[:2]
    scale = min(1.0, max_width / width)
    size = (round(width * scale), round(height * scale))
    canvas = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    for d in detections:
        color = COLORS[d.category]
        x1, y1, x2, y2 = (round(v * scale) for v in (d.box.x1, d.box.y1, d.box.x2, d.box.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        # la police d'OpenCV n'a pas d'accents
        text = unicodedata.normalize("NFKD", label_fr(d.label)).encode("ascii", "ignore").decode()
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - h - 8)
        cv2.rectangle(canvas, (x1 - 1, top), (x1 + w + 6, top + h + 8), color, cv2.FILLED)
        cv2.putText(
            canvas,
            text,
            (x1 + 3, top + h + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

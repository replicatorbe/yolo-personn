"""Image d'une caméra avec les objets détectés."""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from yolo_personn.models.domain import Category, Detection
from yolo_personn.views.labels import label_fr

COLORS = {Category.PERSON: (60, 60, 230), Category.ANIMAL: (40, 170, 240), Category.VEHICLE: (220, 140, 40)}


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
        position = (x1 + 2, max(14, y1 - 5))
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

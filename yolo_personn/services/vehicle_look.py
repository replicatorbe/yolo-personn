"""Estime la couleur et le type d'un véhicule sur sa photo. De nuit, il ne répond pas."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from yolo_personn.models.domain import Box
from yolo_personn.services.image_encoder import ImageEncoder

DARK = 110  # luminosité médiane de l'image : 138 le jour, moins de 100 la nuit
DOORS = (0.25, 0.45, 0.75, 0.70)  # carrosserie sans les vitres ni les roues
BLACK, WHITE = 95, 155
VIVID, VIVID_SHARE = 95, 0.3
HUES = ((10, "red"), (35, "yellow"), (85, "green"), (130, "blue"), (165, "purple"), (181, "red"))
MARGIN = 0.04


def is_dark(image: np.ndarray) -> bool:
    return float(np.median(cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY))) < DARK


class BestShot:
    """Garde la meilleure photo d'un véhicule : grande, nette et entière."""

    def __init__(self) -> None:
        self.image: np.ndarray | None = None
        self.label = "car"
        self.dark = False
        self._score = -1.0

    def add(self, image: np.ndarray, box: Box, confidence: float, label: str) -> None:
        self.label = label
        height, width = image.shape[:2]
        whole = box.x1 > 2 and box.y1 > 2 and box.x2 < width - 2 and box.y2 < height - 2
        score = box.area * confidence * (1.0 if whole else 0.4)
        if score <= self._score * 1.1:
            return
        dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
        y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
        self.image = image[y1:y2, max(0, int(box.x1 - dx)) : min(width, int(box.x2 + dx))].copy()
        self._score, self.dark = score, is_dark(image)


def color_of(vehicle: np.ndarray) -> str:
    """Teinte des portes si elle est franche, sinon leur luminosité."""
    height, width = vehicle.shape[:2]
    x1, y1, x2, y2 = DOORS
    doors = vehicle[int(y1 * height) : int(y2 * height) + 1, int(x1 * width) : int(x2 * width) + 1]
    hue, saturation, value = cv2.cvtColor(doors, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int).T
    vivid = (saturation > VIVID) & (value > 60)
    if vivid.mean() > VIVID_SHARE:
        middle = np.median(hue[vivid])
        return next(name for limit, name in HUES if middle < limit)
    light = np.median(value)
    return "black" if light < BLACK else "gray" if light < WHITE else "white"


class BodyType:
    def __init__(self, encoder: ImageEncoder):
        self._encoder = encoder
        known = json.loads(Path(__file__).with_name("body_types.json").read_text(encoding="utf-8"))
        self._types, self._vectors = known["types"], np.array(known["vectors"], np.float32)

    def of(self, vehicle: np.ndarray) -> str:
        return self._types[int(np.argmax(self._vectors @ self._encoder.encode(vehicle)))]


class VehicleLook:
    def __init__(self, body: BodyType | None = None):
        self._body = body

    def describe(self, vehicle: np.ndarray, label: str, dark: bool) -> tuple[str | None, str | None]:
        """Type et couleur ; `label` vient du détecteur, sûr pour un vélo mais pas pour une camionnette."""
        if label not in ("car", "truck"):
            return label, None
        if dark or vehicle.size == 0:
            return None, None
        return (self._body.of(vehicle) if self._body else None), color_of(vehicle)

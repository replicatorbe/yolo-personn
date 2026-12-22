"""Filtre de mouvement : évite d'analyser une scène figée et repère un changement de scène."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (320, 180)
PIXEL_DELTA = 20
MIN_RATIO = 0.0005  # environ 30 pixels : une personne éloignée
SCENE_RATIO = 0.5  # caméra qui tourne, bascule infrarouge


@dataclass(frozen=True, slots=True)
class Motion:
    moving: bool
    scene_changed: bool


class MotionDetector:
    def __init__(self) -> None:
        self._previous: np.ndarray | None = None

    def update(self, image: np.ndarray) -> Motion:
        gray = cv2.cvtColor(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        previous, self._previous = self._previous, gray
        if previous is None:
            return Motion(True, False)
        ratio = float(np.count_nonzero(cv2.absdiff(gray, previous) > PIXEL_DELTA)) / gray.size
        return Motion(ratio >= MIN_RATIO, ratio >= SCENE_RATIO)

"""Filtre de mouvement : évite d'analyser une scène figée et repère un changement de scène."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (320, 180)
PIXEL_DELTA = 20
MIN_RATIO = 0.0005  # environ 30 pixels : une personne éloignée
SCENE_RATIO = 0.5  # bascule infrarouge, éclairage
# Caméra motorisée qui tourne : presque tous les points de l'image se déplacent ensemble (0,74 à 1 mesuré),
# contre 0,26 au plus quand une voiture traverse l'image d'une caméra fixe
PAN_MIN_CHANGE = 0.02
PAN_POINTS = 0.7
PAN_SHIFT_PX = 1.0


def camera_moved(previous: np.ndarray, current: np.ndarray) -> bool:
    points = cv2.goodFeaturesToTrack(previous, 120, 0.01, 8)
    if points is None:
        return False
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)
    shifts = (moved - points).reshape(-1, 2)[status.ravel() == 1]
    if len(shifts) < 8:
        return False
    share = float(np.mean(np.linalg.norm(shifts, axis=1) > PAN_SHIFT_PX))
    return share >= PAN_POINTS and float(np.linalg.norm(np.median(shifts, axis=0))) > PAN_SHIFT_PX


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
        changed = ratio >= SCENE_RATIO or (ratio >= PAN_MIN_CHANGE and camera_moved(previous, gray))
        return Motion(ratio >= MIN_RATIO, changed)

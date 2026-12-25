"""Dit si une place de parking est occupée, de jour comme de nuit.

Un détecteur d'objets perd une voiture sombre et immobile la nuit. Ici, une petite zone placée là où se trouve
le toit ou le capot suffit : le sol (gravier, pavés) a du grain, la carrosserie est lisse.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from yolo_personn.config import SpotConfig
from yolo_personn.models.parking import SpotState

WIDTH = 1280  # largeur de référence : le grain dépend de la résolution
GRAIN = 3.0  # taille du grain mesuré, en pixels : assez large pour ignorer les rainures d'un toit
SAMPLE_S = 1.0
CONFIRM_S = 15.0  # un piéton ou des phares ne durent pas
DOUBT = 0.1  # autour du seuil, ne pas trancher
# Une voiture change le grain d'un coup (facteur 10 et plus) ; le soleil qui voile l'objectif, bien moins.
SUDDEN_RATIO = 6.5
INFRARED_SUDDEN_RATIO = 2.0  # de nuit, pas de soleil, et une voiture change bien moins le grain
SUDDEN_SAMPLES = 10
MOVE_MEMORY_S = 120.0
GAP_S = 5.0  # images manquantes : le mouvement a pu échapper
SETTLED_S = 7200.0  # sans mouvement vu, un état aussi durable finit par être admis


def is_infrared(image: np.ndarray) -> bool:
    sample = image[::16, ::16].astype(np.int16)
    return float(np.abs(sample[..., 0] - sample[..., 2]).mean()) < 3


def texture(image: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Grain de la zone, rapporté à sa luminosité."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    crop = image[int(y1 * height) : int(y2 * height), int(x1 * width) : int(x2 * width)]
    if width > WIDTH:
        scale = WIDTH / width
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grain = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), GRAIN))
    return float(np.percentile(grain, 75) / (grey.mean() + 5))


class SpotWatcher:
    def __init__(self, config: SpotConfig):
        self._config = config
        self.state: SpotState | None = None
        self.grain = 0.0  # dernière mesure, utile pour régler le seuil
        self._candidate: bool | None = None
        self._candidate_at = 0.0
        self._sampled = float("-inf")
        self._recent: deque[float] = deque(maxlen=SUDDEN_SAMPLES)
        self._moved_at = float("-inf")

    def _watch_movement(self, value: float, ts: float, ratio: float) -> None:
        if ts - self._sampled > GAP_S and self._recent:
            self._recent.clear()
            self._moved_at = ts
        self._recent.append(value)
        if max(self._recent) > ratio * min(self._recent):
            self._moved_at = ts

    def _verdict(self, value: float, infrared: bool) -> bool | None:
        config = self._config
        night = infrared and config.infrared_threshold is not None
        threshold = config.infrared_threshold if night else config.threshold
        if abs(value - threshold) < threshold * DOUBT:
            return None
        return value < threshold

    def update(self, image: np.ndarray, ts: float) -> SpotState | None:
        """Rend le nouvel état quand il change, sinon None."""
        if ts - self._sampled < SAMPLE_S:
            return None
        value = self.grain = texture(image, self._config.box)
        infrared = is_infrared(image)
        self._watch_movement(value, ts, INFRARED_SUDDEN_RATIO if infrared else SUDDEN_RATIO)
        self._sampled = ts
        occupied = self._verdict(value, infrared)
        if occupied is None or (self.state is not None and occupied == self.state.occupied):
            self._candidate = None
            return None
        if occupied != self._candidate:
            self._candidate, self._candidate_at = occupied, ts
            return None
        sudden = self.state is None or self._candidate_at - self._moved_at < MOVE_MEMORY_S
        if ts - self._candidate_at < (CONFIRM_S if sudden else SETTLED_S):
            return None
        since = None if self.state is None else self._candidate_at
        self.state = SpotState(
            self._config.id, self._config.name, occupied, since, by_plate=bool(self._config.plate)
        )
        self._candidate = None
        return self.state

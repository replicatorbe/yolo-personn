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
from yolo_personn.services.car_check import CarCheck

WIDTH = 1280  # largeur de référence : le grain dépend de la résolution
GRAIN = 3.0  # taille du grain mesuré, en pixels : assez large pour ignorer les rainures d'un toit
SAMPLE_S = 1.0
ARRIVED_S = 5.0  # un piéton ou des phares ne couvrent pas la place aussi longtemps
LEFT_S = 15.0  # le soleil qui voile l'objectif imite un départ pendant plusieurs secondes
DOUBT = 0.1  # autour du seuil, ne pas trancher
# Une voiture change le grain d'un coup (facteur 10 et plus) ; le soleil qui voile l'objectif, bien moins.
SUDDEN_RATIO = 6.5
INFRARED_SUDDEN_RATIO = 2.0  # de nuit, pas de soleil, et une voiture change bien moins le grain
SUDDEN_SAMPLES = 10
MOVE_MEMORY_S = 120.0
# Le soleil sur l'objectif efface le grain partout : la place est alors comparée au sol voisin.
VEIL = 100.0  # luminosité du point le plus sombre du sol : 38 à 99 par temps clair, moins de 75 la nuit
VEILED_GROUND = 0.018  # sol encore lisible ; en dessous, gouttes ou voile trop épais
VEILED_EMPTY, VEILED_DOUBT = (
    0.3,
    0.2,
)  # part du grain du sol : 0.19 au plus avec une voiture, 0.34 au moins sans
VEILED_SUDDEN_RATIO = 2.5
WITNESS_S = 30.0  # entre la voiture vue sur le chemin et la place couverte : 15 s au plus, mesuré
GAP_S = 5.0  # images manquantes : le mouvement a pu échapper
SETTLED_S = 7200.0  # sans mouvement vu, un état aussi durable finit par être admis
# le voile lisse l'image, il n'ajoute pas de grain : du sol vu aussi longtemps de jour est du sol.
# En noir et blanc, à l'aube, la carrosserie prend peu à peu du grain : ce délai ne vaut pas.
CLEAR_S = 300.0


def is_infrared(image: np.ndarray) -> bool:
    sample = image[::16, ::16].astype(np.int16)
    return float(np.abs(sample[..., 0] - sample[..., 2]).mean()) < 3


def _grey(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    crop = image[int(y1 * height) : int(y2 * height), int(x1 * width) : int(x2 * width)]
    if width > WIDTH:
        scale = WIDTH / width
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _grain(grey: np.ndarray) -> float:
    grain = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), GRAIN))
    return float(np.percentile(grain, 75) / (grey.mean() + 5))


def texture(image: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Grain de la zone, rapporté à sa luminosité."""
    return _grain(_grey(image, box))


class SpotWatcher:
    def __init__(self, config: SpotConfig, car_check: CarCheck | None = None):
        self._config = config
        self._car_check = car_check if config.check_car else None
        self.state: SpotState | None = None
        self.grain = 0.0  # dernière mesure, utile pour régler le seuil
        self._candidate: bool | None = None
        self._candidate_at = 0.0
        self._sampled = float("-inf")
        self._recent: deque[float] = deque(maxlen=SUDDEN_SAMPLES)
        self._moved_at = float("-inf")
        self._infrared: bool | None = None
        self._cleared_at = float("-inf")  # saut du grain vu sous voile : ne vaut que pour un départ

    def _veiled_share(self, image: np.ndarray, value: float, infrared: bool) -> float | None:
        """Sous voile, grain de la place rapporté à celui du sol voisin ; sinon None."""
        if self._config.ground is None or infrared:
            return None
        ground = _grey(image, self._config.ground)
        grain = _grain(ground)
        if np.percentile(ground, 1) < VEIL or grain < VEILED_GROUND:
            return None
        return value / grain

    def _watch_movement(self, value: float, ts: float, ratio: float) -> None:
        if ts - self._sampled > GAP_S and self._recent:
            self._recent.clear()
            self._moved_at = ts
        self._recent.append(value)
        if max(self._recent) > ratio * min(self._recent):
            self._moved_at = ts

    def _verdict(self, value: float, infrared: bool, share: float | None) -> bool | None:
        if share is not None and share >= VEILED_DOUBT:
            return False if share >= VEILED_EMPTY else None
        config = self._config
        night = infrared and config.infrared_threshold is not None
        threshold = config.infrared_threshold if night else config.threshold
        if abs(value - threshold) < threshold * DOUBT:
            return None
        return value < threshold

    def update(
        self, image: np.ndarray, ts: float, read_at: float | None = None, seen_at: float | None = None
    ) -> SpotState | None:
        """Rend le nouvel état quand il change, sinon None.

        `read_at` : plaque de la voiture habituelle lue à l'instant ; une arrivée se passe alors de saut.
        `seen_at` : dernière voiture vue sur le chemin, si des caméras le surveillent. Sans elle, un saut ne
        prouve rien : des gouttes sur l'objectif lissent le sol comme une carrosserie.
        """
        if ts - self._sampled < SAMPLE_S:
            return None
        infrared = is_infrared(image)
        if infrared != self._infrared:  # une attente commencée la nuit ne vaut pas pour le jour
            self._infrared, self._candidate = infrared, None
        box = (infrared and self._config.infrared_box) or self._config.box
        value = self.grain = texture(image, box)
        self._watch_movement(value, ts, INFRARED_SUDDEN_RATIO if infrared else SUDDEN_RATIO)
        self._sampled = ts
        share = self._veiled_share(image, value, infrared)
        if share is not None and value > VEILED_SUDDEN_RATIO * min(self._recent):
            self._cleared_at = ts
        occupied = self._verdict(value, infrared, share)
        if occupied is None or (self.state is not None and occupied == self.state.occupied):
            self._candidate = None
            return None
        if occupied != self._candidate:
            self._candidate, self._candidate_at = occupied, ts
            return None
        moved_at = self._moved_at if occupied else max(self._moved_at, self._cleared_at)
        sudden = self.state is None or self._candidate_at - moved_at < MOVE_MEMORY_S
        if occupied and self.state is not None and seen_at is not None:
            sudden = sudden and abs(self._candidate_at - seen_at) <= WITNESS_S
        since = self._candidate_at
        if not sudden and occupied and read_at is not None:
            sudden, since = True, max(since, read_at)
        slow = SETTLED_S if occupied or infrared else CLEAR_S
        quick = ARRIVED_S if occupied else LEFT_S
        if ts - since < (quick if sudden else slow):
            return None
        if not occupied and self._car_check is not None and self._car_check.covers(image, box):
            if self.state is not None:  # carrosserie mouillée : tout reprendre, puis reposer la question
                self._candidate = None
                return None
            occupied = True
        since = None if self.state is None else since
        self.state = SpotState(
            self._config.id, self._config.name, occupied, since, by_plate=bool(self._config.plate)
        )
        self._candidate = None
        return self.state

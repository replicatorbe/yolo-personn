"""Avant d'annoncer un départ : le modèle précis voit-il encore une voiture sur la place ?

Des gouttes de pluie sur la carrosserie lui donnent le grain du gravier, et la place semble vide.
Ce modèle manque parfois une voiture garée, mais n'en invente pas sur une place vide : il ne sert qu'à
retenir un départ, jamais à l'annoncer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from yolo_personn.models.domain import Box, Category

if TYPE_CHECKING:
    from yolo_personn.services.animal_check import AnimalCheck

log = logging.getLogger(__name__)
SURE = 0.5  # mesuré : 0.81 au moins avec la voiture, rien sans elle
COVERED = 0.8  # part de la zone que la voiture doit couvrir


def _share(box: Box, x1: float, y1: float, x2: float, y2: float) -> float:
    wide = max(0.0, min(box.x2, x2) - max(box.x1, x1))
    high = max(0.0, min(box.y2, y2) - max(box.y1, y1))
    return wide * high / ((x2 - x1) * (y2 - y1))


class CarCheck:
    def __init__(self, check: AnimalCheck):
        self._check = check

    def covers(self, image: np.ndarray, zone: tuple[float, float, float, float]) -> bool:
        """`zone` en fractions de l'image."""
        try:
            found = self._check.detect(image)
        except Exception:  # sans avis, la mesure du grain décide seule
            log.exception("second avis impossible, la place est jugée sur son grain")
            return False
        height, width = image.shape[:2]
        x1, y1, x2, y2 = zone
        place = (x1 * width, y1 * height, x2 * width, y2 * height)
        return any(
            d.category is Category.VEHICLE
            and d.label != "bicycle"
            and d.confidence >= SURE
            and _share(d.box, *place) >= COVERED
            for d in found
        )

"""Voit une voiture entrer ou sortir par le portail, sans attendre qu'elle soit garée."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.geometry import Polygon, ZoneFilter
from yolo_personn.services.tracker import Track

POINTS = 41
STEADY = 3  # images de suite du même côté : un cadre tremble la nuit, sous les phares
SHIFT = 0.12  # déplacement minimal du bord qui franchit, en part de la largeur
GONE_S = 5.0
REPEAT_S = 20.0  # un seul franchissement, même si le suivi change de voiture en route


@dataclass(slots=True)
class _Car:
    inside: bool | None = None  # côté admis
    side: bool | None = None  # côté vu à la dernière image, et combien de fois de suite
    times: int = 0
    edges: tuple[float, float] = (0.0, 0.0)  # bords gauche et droit quand le côté a été admis
    seen: float = 0.0


class EntranceWatch:
    """`zone` : juste derrière le portail. Une voiture y entre par l'avant et la quitte par l'arrière."""

    def __init__(self, zone: list[Polygon]):
        self._zone = ZoneFilter(zone, [])
        self._cars: dict[int, _Car] = {}
        self._told = float("-inf")

    def _touches(self, box: Box, width: int, height: int) -> bool:
        y = min(box.y2 / height, 0.999)
        return any(
            self._zone.accepts((min(x, 0.999), y)) for x in np.linspace(box.x1, box.x2, POINTS) / width
        )

    def update(self, image: np.ndarray, tracks: Iterable[Track], ts: float) -> bool | None:
        """Vrai si une voiture entre, faux si elle sort, sinon None."""
        height, width = image.shape[:2]
        self._cars = {i: car for i, car in self._cars.items() if ts - car.seen <= GONE_S}
        crossed = None
        for track in tracks:
            if track.category is not Category.VEHICLE or track.label == "bicycle" or track.last_ts != ts:
                continue
            car = self._cars.setdefault(track.id, _Car())
            car.seen = ts
            side = self._touches(track.box, width, height)
            car.times = car.times + 1 if side == car.side else 1
            car.side = side
            if car.times < STEADY or side == car.inside:
                continue
            edges = (track.box.x1 / width, track.box.x2 / width)
            moved = max(abs(a - b) for a, b in zip(edges, car.edges, strict=True)) >= SHIFT
            if car.inside is not None and moved:
                crossed = side
            car.inside, car.edges = side, edges
        if crossed is None or ts - self._told < REPEAT_S:
            return None
        self._told = ts
        return crossed

"""Repère le véhicule garé devant le portail. Le suivi ne convient pas : il le prendrait pour du décor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from yolo_personn.models.domain import Box, Category, Detection
from yolo_personn.models.gate_stay import GateStay, GateVehicle
from yolo_personn.models.geometry import Polygon, ZoneFilter
from yolo_personn.services.vehicle_look import BestShot, VehicleLook

ON_ZONE = 0.4  # part du bas du cadre posée sur la zone ; un véhicule sur la route à côté : 0,2
STAYS_ON_ZONE = 0.3
HIDDEN = 0.2
SAME_IOU = 0.5
POINTS = 21


def _hides(person: Box, vehicle: Box) -> bool:
    width = min(person.x2, vehicle.x2) - max(person.x1, vehicle.x1)
    height = min(person.y2, vehicle.y2) - max(person.y1, vehicle.y1)
    return width > 0 and height > 0 and width * height >= HIDDEN * vehicle.area


class GateVehicleWatch:
    def __init__(self, camera_id: str, zone: list[Polygon], wait_s: float, look: VehicleLook):
        self._camera_id = camera_id
        self._zone = ZoneFilter(zone, [])
        self._wait_s = wait_s
        self._look = look
        self._stay: GateStay | None = None
        self._was_free = False  # au démarrage, un véhicule déjà là n'a pas de provenance connue
        self._shot = BestShot()
        self._plate: tuple[str, str | None] | None = None  # plaque et nom
        self.vehicle: GateVehicle | None = None

    @property
    def photo(self) -> np.ndarray | None:
        return self._shot.image

    def _on_zone(self, box: Box, width: int, height: int) -> float:
        xs = np.linspace(box.x1, box.x2, POINTS) / width
        return sum(self._zone.accepts((x, box.y2 / height)) for x in xs) / POINTS

    def update(
        self, image: np.ndarray, detections: list[Detection], ts: float, at_home: Callable[[Box], bool]
    ) -> bool:
        """Vrai si `vehicle` vient de changer. `at_home` : ce cadre n'est pas dans la rue."""
        height, width = image.shape[:2]
        shares = [
            (self._on_zone(d.box, width, height), d.confidence, d)
            for d in detections
            if d.category is Category.VEHICLE and d.label != "bicycle"
        ]
        share, _, best = max(shares, key=lambda s: s[:2], default=(0.0, 0.0, None))
        if best is None or share < (ON_ZONE if self._stay is None else STAYS_ON_ZONE):
            return self._unseen(detections, ts)
        box = best.box
        if self._stay is None:
            x, y = box.foot
            inside = self._was_free and at_home(box) and not self._zone.accepts((x / width, y / height))
            self._stay = GateStay(box, ts, self._wait_s, ours=inside)
        self._stay.see(box, ts)
        since = self._stay.since
        if self.vehicle is None:
            self._shot.add(image, box, best.confidence, best.label)
        if self.vehicle is not None or since is None:
            return False
        plate, name = self._plate or (None, None)
        kind, color = self._look.describe(self._shot.image, self._shot.label, self._shot.dark)
        self.vehicle = GateVehicle(self._camera_id, since, kind, color, name, plate)
        return True

    def _unseen(self, detections: list[Detection], ts: float) -> bool:
        if self._stay is None:
            self._was_free = True
            return False
        people = [d.box for d in detections if d.category is Category.PERSON]
        if not self._stay.gone(ts, any(_hides(p, self._stay.box) for p in people)):
            return False
        told, self.vehicle = self.vehicle, None
        self._stay, self._shot, self._plate = None, BestShot(), None
        return told is not None

    def read(self, plate: str, name: str | None, ours: bool, box: Box) -> bool:
        """Plaque lue sur le véhicule de ce cadre. Vrai si `vehicle` vient de changer."""
        if self._stay is None or box.iou(self._stay.box) < SAME_IOU:
            return False
        self._plate = plate, name
        told = self.vehicle is not None
        if ours:
            self._stay.ours, self.vehicle = True, None
        elif told:
            self.vehicle = replace(self.vehicle, name=name, plate=plate)
        return told

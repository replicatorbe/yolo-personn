"""Suit les véhicules de la rue et rend chaque passage une seule fois."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.traffic import Journey, StreetPass
from yolo_personn.services.tracker import Track
from yolo_personn.services.vehicle_look import VehicleLook, is_dark

GONE_S = 1.5
SETTLE_S = 4.0  # le suivi s'accroche parfois ensuite à une voiture garée
SAME_GAP_S = 1.5  # véhicule perdu puis retrouvé pendant son passage
SAME_REACH = 0.12
MARGIN = 0.04


@dataclass(slots=True)
class _Vehicle:
    journey: Journey
    from_home: bool
    at_home: bool = False
    label: str = "car"
    score: float = -1.0
    photo: np.ndarray | None = None
    dark: bool = False
    told: bool = False


def _cut(image: np.ndarray, box: Box) -> np.ndarray:
    height, width = image.shape[:2]
    dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
    y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
    return image[y1:y2, max(0, int(box.x1 - dx)) : min(width, int(box.x2 + dx))].copy()


class TrafficWatch:
    def __init__(self, camera_id: str, approaching: str, look: VehicleLook):
        self._camera_id = camera_id
        self._directions = {True: approaching, False: "down" if approaching == "up" else "up"}
        self._look = look
        self._vehicles: dict[int, _Vehicle] = {}
        self._last: Journey | None = None

    def update(
        self, image: np.ndarray, tracks: list[Track], ts: float, in_street: Callable[[Box], bool]
    ) -> list[StreetPass]:
        height, width = image.shape[:2]
        for track in tracks:
            if track.category is not Category.VEHICLE or track.last_ts != ts:
                continue
            box, home = track.box, not in_street(track.box)
            foot = box.y2 / height
            vehicle = self._vehicles.get(track.id)
            if vehicle is None:
                vehicle = self._vehicles[track.id] = _Vehicle(Journey(ts, foot), from_home=home)
            vehicle.journey.add(foot, ts)
            vehicle.at_home, vehicle.label = home, track.label
            whole = box.x1 > 2 and box.y1 > 2 and box.x2 < width - 2 and box.y2 < height - 2
            score = box.area * track.confidence * (1.0 if whole else 0.4)
            if not vehicle.told and score > vehicle.score * 1.1:
                vehicle.score, vehicle.photo, vehicle.dark = score, _cut(image, box), is_dark(image)
        passes = []
        for key, vehicle in list(self._vehicles.items()):
            journey = vehicle.journey
            gone = ts - journey.last_ts > GONE_S
            settled = journey.approaching is not None and ts - journey.settled_at > SETTLE_S
            if (gone or settled) and not vehicle.told:
                vehicle.told = True
                if (found := self._pass(vehicle)) is not None:
                    passes.append(found)
                vehicle.photo = None
            if gone:
                del self._vehicles[key]
        return passes

    def _pass(self, vehicle: _Vehicle) -> StreetPass | None:
        journey, last = vehicle.journey, self._last
        if journey.approaching is None or vehicle.from_home or vehicle.at_home or vehicle.photo is None:
            return None
        self._last = journey
        if (
            last is not None
            and last.approaching == journey.approaching
            and 0 <= journey.started_at - last.last_ts <= SAME_GAP_S
            and abs(journey.start - last.end) <= SAME_REACH
        ):
            return None
        kind, color = self._look.describe(vehicle.photo, vehicle.label, vehicle.dark)
        direction = self._directions[journey.approaching]
        return StreetPass(self._camera_id, journey.started_at, direction, kind, color)

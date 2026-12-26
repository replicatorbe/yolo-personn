"""Suit les véhicules de la rue et rend chaque passage une seule fois."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.traffic import Journey, StreetPass
from yolo_personn.services.tracker import Track
from yolo_personn.services.vehicle_look import BestShot, VehicleLook

GONE_S = 1.5
SETTLE_S = 4.0  # le suivi s'accroche parfois ensuite à une voiture garée
SAME_GAP_S = 1.5  # véhicule perdu puis retrouvé pendant son passage
SAME_REACH = 0.12


@dataclass(slots=True)
class _Vehicle:
    journey: Journey
    from_home: bool
    at_home: bool = False
    shot: BestShot = field(default_factory=BestShot)
    told: bool = False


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
        height = image.shape[0]
        for track in tracks:
            if track.category is not Category.VEHICLE or track.last_ts != ts:
                continue
            box, home = track.box, not in_street(track.box)
            foot = box.y2 / height
            vehicle = self._vehicles.get(track.id)
            if vehicle is None:
                vehicle = self._vehicles[track.id] = _Vehicle(Journey(ts, foot), from_home=home)
            vehicle.journey.add(foot, ts)
            vehicle.at_home = home
            if not vehicle.told:
                vehicle.shot.add(image, box, track.confidence, track.label)
        passes = []
        for key, vehicle in list(self._vehicles.items()):
            journey = vehicle.journey
            gone = ts - journey.last_ts > GONE_S
            settled = journey.approaching is not None and ts - journey.settled_at > SETTLE_S
            if (gone or settled) and not vehicle.told:
                vehicle.told = True
                if (found := self._pass(vehicle)) is not None:
                    passes.append(found)
                vehicle.shot = BestShot()
            if gone:
                del self._vehicles[key]
        return passes

    def _pass(self, vehicle: _Vehicle) -> StreetPass | None:
        journey, last = vehicle.journey, self._last
        if journey.approaching is None or vehicle.from_home or vehicle.at_home or vehicle.shot.image is None:
            return None
        self._last = journey
        if (
            last is not None
            and last.approaching == journey.approaching
            and 0 <= journey.started_at - last.last_ts <= SAME_GAP_S
            and abs(journey.start - last.end) <= SAME_REACH
        ):
            return None
        kind, color = self._look.describe(vehicle.shot.image, vehicle.shot.label, vehicle.shot.dark)
        direction = self._directions[journey.approaching]
        return StreetPass(self._camera_id, journey.started_at, direction, kind, color)

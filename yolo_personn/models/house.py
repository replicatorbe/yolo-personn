"""Ce qui se passe à la maison, toutes caméras réunies."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from yolo_personn.models.geometry import Point, Polygon, ZoneFilter

GATE_GAP_S = 2.0  # détection perdue un instant : la personne attend toujours
GATE_REPEAT_S = 60.0


class Place(StrEnum):
    """Du plus proche de la maison au plus éloigné."""

    PROPERTY = "property"
    GATE = "gate"
    STREET = "street"


def closest(places: Iterable[Place | None]) -> Place | None:
    found = set(places)
    return next((p for p in Place if p in found), None)


class PlaceFinder:
    """Sans zone dessinée, une caméra ne voit que la propriété ; sinon, hors des zones, c'est la rue."""

    def __init__(self, inside: list[Polygon], gate: list[Polygon]):
        self._zones = [
            (place, ZoneFilter(zone, []))
            for place, zone in ((Place.PROPERTY, inside), (Place.GATE, gate))
            if zone
        ]

    def at(self, point: Point) -> Place:
        if not self._zones:
            return Place.PROPERTY
        return next((place for place, zone in self._zones if zone.accepts(point)), Place.STREET)


@dataclass(frozen=True, slots=True)
class HouseState:
    """Où des personnes sont vues en ce moment."""

    places: frozenset[Place]
    cameras: tuple[str, ...]  # celles qui voient quelqu'un au plus près de la maison
    offline: tuple[str, ...]

    @property
    def place(self) -> Place | None:
        return closest(self.places)

    @property
    def complete(self) -> bool:
        return not self.offline


class House:
    def __init__(self, cameras: Iterable[str]):
        self._online = dict.fromkeys(cameras, False)
        self._until: dict[tuple[str, Place], float] = {}

    def set_online(self, camera_id: str, online: bool) -> None:
        self._online[camera_id] = online

    def seen(self, camera_id: str, place: Place, until: float) -> None:
        self._until[camera_id, place] = until

    def state(self, ts: float) -> HouseState:
        self._until = {key: until for key, until in self._until.items() if until >= ts}
        places = frozenset(place for _, place in self._until)
        nearest = closest(places)
        return HouseState(
            places,
            tuple(sorted(camera for camera, place in self._until if place is nearest)),
            tuple(camera for camera, online in self._online.items() if not online),
        )

    def clear(self) -> None:
        """Arrêt de l'application : plus rien n'est vu."""
        self._until = {}
        self._online = dict.fromkeys(self._online, False)


class GateWatch:
    """Quelqu'un reste devant le portail : il vient sans doute sonner."""

    def __init__(self, wait_s: float):
        self._wait_s = wait_s
        self._people: dict[int, tuple[float, float]] = {}  # personne suivie -> première et dernière vue
        self._told = float("-inf")

    def update(self, people: Iterable[int], ts: float) -> bool:
        self._people = {i: seen for i, seen in self._people.items() if ts - seen[1] <= GATE_GAP_S}
        for person in people:
            first, _ = self._people.get(person, (ts, ts))
            self._people[person] = (first, ts)
        waiting = any(last - first >= self._wait_s for first, last in self._people.values())
        if not waiting or ts - self._told < GATE_REPEAT_S:
            return False
        self._told = ts
        return True

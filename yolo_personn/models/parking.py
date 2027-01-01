"""État d'une place de parking et identité de la voiture garée."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass

from yolo_personn.models.plates import clean, compatible

UNIDENTIFIED = "Véhicule non identifié"
OTHER = "Autre véhicule"


@dataclass(frozen=True, slots=True)
class SpotState:
    """L'identité ne vient que d'une plaque lue, jamais d'une habitude."""

    spot_id: str
    name: str
    occupied: bool
    since: float | None  # None : déjà dans cet état au démarrage
    by_plate: bool = False  # la plaque de la voiture habituelle est connue : l'identité peut être vérifiée
    vehicle: str | None = None
    usual: bool | None = None  # voiture habituelle, autre voiture, ou None : non identifiée

    @property
    def unidentified(self) -> bool:
        return self.occupied and self.by_plate and self.usual is None

    @property
    def car(self) -> str:
        """Où est la voiture habituelle : une voiture non identifiée est peut-être elle."""
        if self.unidentified:
            return "unknown"
        return "home" if self.occupied and self.usual else "away"

    @property
    def visitor(self) -> str | None:
        return self.vehicle if self.usual is False else None

    @property
    def label(self) -> str:
        return UNIDENTIFIED if self.unidentified else self.vehicle or self.name


@dataclass(frozen=True, slots=True)
class SpotChange:
    """Arrivée ou départ observé sur une place."""

    camera_id: str
    name: str
    occupied: bool
    at: float


@dataclass(frozen=True, slots=True)
class Movement:
    """Arrivée ou départ d'un véhicule ; `vehicle` et `usual` sont nuls s'il n'est pas identifié."""

    spot_id: str
    arrived: bool
    at: float
    vehicle: str | None
    group: str | None
    usual: bool | None


class VehicleSightings:
    """Dernier véhicule vu par chaque caméra ailleurs que dans la rue, partagé entre elles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, float] = {}

    def saw(self, camera_id: str, ts: float) -> None:
        with self._lock:
            self._seen[camera_id] = ts

    def last(self, camera_ids: Iterable[str]) -> float:
        with self._lock:
            return max((self._seen.get(i, float("-inf")) for i in camera_ids), default=float("-inf"))


class ParkedPlates:
    """Plaques des voitures habituelles, partagées entre les caméras : garées ou non, vues quand."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plates: frozenset[str] = frozenset()
        self._seen: dict[str, float] = {}  # voitures habituelles -> dernière lecture en mouvement

    def expect(self, plate: str) -> None:
        """Déclare la voiture habituelle d'une place."""
        if plate := clean(plate):
            with self._lock:
                self._seen.setdefault(plate, float("-inf"))

    def usual(self, plate: str) -> bool:
        with self._lock:
            return any(compatible(plate, p) for p in self._seen)

    def saw(self, plate: str, ts: float) -> None:
        with self._lock:
            for usual, last in self._seen.items():
                if compatible(plate, usual):
                    self._seen[usual] = max(last, ts)

    def last_seen(self, plate: str) -> float:
        with self._lock:
            return self._seen.get(clean(plate), float("-inf"))

    def set(self, plate: str, parked: bool) -> None:
        if plate := clean(plate):
            with self._lock:
                self._plates = self._plates | {plate} if parked else self._plates - {plate}

    def snapshot(self) -> ParkedPlates:
        """Voitures garées à cet instant, sans suivre les changements ultérieurs."""
        copy = ParkedPlates()
        copy._plates = self._plates
        return copy

    def __contains__(self, plate: str) -> bool:
        return any(compatible(plate, p) for p in self._plates)

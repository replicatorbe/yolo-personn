"""Regroupe les passages proches dans le temps en une même sortie, pour l'affichage."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from yolo_personn.models.domain import Category
from yolo_personn.models.parking import SpotChange
from yolo_personn.models.repository import Visit

GAP_S = 120.0


@dataclass(slots=True)
class Outing:
    start: float
    end: float
    visits: list[Visit] = field(default_factory=list)
    changes: list[SpotChange] = field(default_factory=list)

    @property
    def cover(self) -> Visit | None:
        photos = [v for v in self.visits if v.photo_id]
        people = [v for v in photos if v.label == Category.PERSON]
        return next(iter(people or photos), None)

    @property
    def photos(self) -> int:
        return sum(v.photo_id is not None for v in self.visits)

    @property
    def cameras(self) -> int:
        return len({v.camera_id for v in self.visits})

    @property
    def vehicles(self) -> list[str]:
        """Véhicules reconnus à leur plaque."""
        return sorted({v.vehicle.name for v in self.visits if v.vehicle})


def _belongs(item: Visit | SpotChange) -> bool:
    # les voitures inconnues de la rue passent sans arrêt : elles relieraient toute la journée
    return isinstance(item, SpotChange) or item.label == Category.PERSON or item.vehicle is not None


def group(visits: Iterable[Visit], changes: Iterable[SpotChange] = ()) -> list[Outing]:
    """Sorties et passages isolés, du plus récent au plus ancien."""
    outings: list[Outing] = []
    current: Outing | None = None
    for item in sorted([*visits, *changes], key=lambda i: i.at):
        end = item.at if isinstance(item, SpotChange) else max(item.at, item.until)
        if not _belongs(item):
            outings.append(Outing(item.at, end, [item]))
            continue
        if current is None or item.at - current.end > GAP_S:
            current = Outing(item.at, end)
            outings.append(current)
        current.end = max(current.end, end)
        (current.changes if isinstance(item, SpotChange) else current.visits).append(item)
    return sorted(outings, key=lambda o: o.start, reverse=True)

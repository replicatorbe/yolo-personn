"""Zones d'une caméra, en fractions de l'image (0 à 1)."""

from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float]
Polygon = list[Point]


def contains(polygon: Polygon, point: Point) -> bool:
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


@dataclass(frozen=True, slots=True)
class ZoneFilter:
    include: list[Polygon]
    exclude: list[Polygon]

    def accepts(self, point: Point) -> bool:
        # un objet coupé par le bord de l'image a son pied exactement à 1.0
        x, y = (min(max(v, 0.0), 0.9999) for v in point)
        if self.include and not any(contains(p, (x, y)) for p in self.include):
            return False
        return not any(contains(p, (x, y)) for p in self.exclude)

"""Véhicules qui passent dans la rue : trajet, sens et description."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

MIN_TRAVEL = 0.10  # part de la hauteur de l'image
WITHIN_S = 8.0  # une voiture garée dérive parfois, mais jamais si vite
STEADY = 0.7  # part du trajet faite dans le même sens
JUMP = 0.75  # un seul saut entre deux voitures garées n'est pas un trajet


@dataclass(frozen=True, slots=True)
class StreetPass:
    camera_id: str
    at: float
    direction: str  # up ou down
    kind: str | None  # type estimé
    color: str | None  # couleur estimée


@dataclass(slots=True)
class Journey:
    """Positions du bas d'un véhicule : elles descendent dans l'image quand il s'approche."""

    started_at: float
    start: float
    approaching: bool | None = None  # None : pas encore de vrai déplacement
    settled_at: float = 0.0
    last_ts: float = 0.0
    end: float = 0.0
    _recent: deque[tuple[float, float]] = field(default_factory=deque)

    def add(self, foot: float, ts: float) -> None:
        self.last_ts, self.end = ts, foot
        self._recent.append((ts, foot))
        while ts - self._recent[0][0] > WITHIN_S:
            self._recent.popleft()
        if self.approaching is not None:
            return
        feet = [y for _, y in self._recent]
        travel = feet[-1] - feet[0]
        steps = [abs(b - a) for a, b in zip(feet, feet[1:], strict=False)]
        if abs(travel) < MIN_TRAVEL or max(steps) > JUMP * abs(travel):
            return
        if abs(travel) >= STEADY * sum(steps):
            self.approaching, self.settled_at = travel > 0, ts

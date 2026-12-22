"""État d'une place de parking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SpotState:
    """Dit qu'une place est occupée, pas par quelle voiture."""

    spot_id: str
    name: str
    occupied: bool
    since: float | None  # None : déjà dans cet état au démarrage


@dataclass(frozen=True, slots=True)
class SpotChange:
    """Arrivée ou départ observé sur une place."""

    camera_id: str
    name: str
    occupied: bool
    at: float

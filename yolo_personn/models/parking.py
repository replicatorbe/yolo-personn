"""État d'une place de parking."""

from __future__ import annotations

from dataclasses import dataclass

from yolo_personn.models.plates import clean, compatible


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


class ParkedPlates:
    """Plaques des voitures garées, partagées entre les caméras."""

    def __init__(self) -> None:
        self._plates: frozenset[str] = frozenset()

    def set(self, plate: str, parked: bool) -> None:
        if plate := clean(plate):
            self._plates = self._plates | {plate} if parked else self._plates - {plate}

    def snapshot(self) -> ParkedPlates:
        """Copie qui ne suit pas les changements ultérieurs."""
        copy = ParkedPlates()
        copy._plates = self._plates
        return copy

    def __contains__(self, plate: str) -> bool:
        return any(compatible(plate, p) for p in self._plates)

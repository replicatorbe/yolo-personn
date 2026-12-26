"""Véhicule arrêté devant le portail : d'où il vient, depuis quand, est-il parti."""

from __future__ import annotations

from dataclasses import dataclass

from yolo_personn.models.domain import Box

STILL_IOU = 0.7
LEFT_S = 5.0  # il bougeait, puis n'est plus vu
MISSED_S = 20.0  # immobile puis plus vu : sans doute une détection manquée
DELIVERY = ("van", "truck", "pickup")


@dataclass(frozen=True, slots=True)
class GateVehicle:
    camera_id: str
    since: float
    kind: str | None  # type estimé
    color: str | None  # couleur estimée
    name: str | None = None  # véhicule enregistré, reconnu par sa plaque
    plate: str | None = None

    @property
    def delivery(self) -> bool:
        """Simple supposition : un livreur en voiture passe pour un visiteur."""
        return self.kind in DELIVERY


class GateStay:
    """`ours` : voiture de la maison ou venue de l'intérieur, jamais annoncée."""

    def __init__(self, box: Box, ts: float, wait_s: float, ours: bool):
        self.ours = ours
        self.box = self._anchor = box
        self._still_since = self._last_ts = ts
        self._wait_s = wait_s
        self._missing_since: float | None = None

    def see(self, box: Box, ts: float) -> None:
        if box.iou(self._anchor) < STILL_IOU:
            self._anchor, self._still_since = box, ts
        self.box, self._last_ts, self._missing_since = box, ts, None

    @property
    def since(self) -> float | None:
        """Début de l'arrêt, une fois assez long."""
        stopped = self._last_ts - self._still_since >= self._wait_s
        return self._still_since if stopped and not self.ours else None

    def gone(self, ts: float, hidden: bool) -> bool:
        """À appeler quand il n'est pas vu ; `hidden` : quelqu'un est devant."""
        if hidden or self._missing_since is None:
            self._missing_since = None if hidden else ts
            return False
        return ts - self._missing_since > (LEFT_S if self.since is None else MISSED_S)

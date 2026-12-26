"""Objets du domaine, sans dépendance aux autres couches."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from yolo_personn.models.house import Place


class Category(StrEnum):
    PERSON = "person"
    ANIMAL = "animal"
    VEHICLE = "vehicle"


@dataclass(frozen=True, slots=True)
class Box:
    """Rectangle en pixels de l'image analysée."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def size(self) -> float:
        return math.sqrt(self.area)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def foot(self) -> tuple[float, float]:
        """Milieu du bord bas : là où l'objet touche le sol."""
        return (self.x1 + self.x2) / 2, self.y2

    def distance(self, other: Box) -> float:
        return math.dist(self.center, other.center)

    def iou(self, other: Box) -> float:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        if w <= 0 or h <= 0:
            return 0.0
        inter = w * h
        return inter / (self.area + other.area - inter)


@dataclass(frozen=True, slots=True)
class Detection:
    category: Category
    label: str
    confidence: float
    box: Box


def new_event_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(slots=True)
class PresenceEvent:
    """Présence d'une catégorie devant une caméra. Heures en secondes epoch."""

    camera_id: str
    category: Category
    label: str
    confidence: float
    started_at: float
    last_seen: float
    ended_at: float | None = None
    place: Place | None = None  # au plus près de la maison
    id: str = field(default_factory=new_event_id)


@dataclass(slots=True)
class Sighting:
    """Passage d'un objet suivi, illustré par sa meilleure photo."""

    camera_id: str
    category: Category
    label: str
    confidence: float
    started_at: float
    ended_at: float
    photo: str | None = None  # chemin relatif au dossier des photos
    passage_id: str | None = None  # plaque lue pendant ce passage
    id: str = field(default_factory=new_event_id)

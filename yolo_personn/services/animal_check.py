"""Second avis sur une photo de « personne » : un modèle plus précis y voit-il un animal ?

Il ne sert qu'à classer la photo. De nuit, il prend parfois une vraie personne pour un animal : il ne doit
jamais retenir une présence ni une alerte.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Category
from yolo_personn.services.detector import Detector

ANIMAL = 0.25
PERSON = 0.1


class AnimalCheck(Protocol):
    def label(self, photo: np.ndarray) -> str | None:
        """Nom de l'animal vu à la place d'une personne, sinon None."""


class ModelCheck:
    def __init__(self, detector: Detector):
        self._detector = detector

    def label(self, photo: np.ndarray) -> str | None:
        found = self._detector.detect(photo, PERSON)
        animals = [d for d in found if d.category is Category.ANIMAL and d.confidence >= ANIMAL]
        if not animals or any(d.category is Category.PERSON for d in found):
            return None
        return max(animals, key=lambda d: d.confidence).label

"""Second avis sur une « personne » : un modèle plus précis y voit-il un animal, ou rien du tout ?

De près ou de dos, un chien est parfois lu « personne ». Mais ce modèle prend aussi parfois une vraie personne
penchée, ou vue de nuit, pour un animal : dans le doute, la personne est gardée.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Box, Category, Detection
from yolo_personn.services.detector import Detector
from yolo_personn.services.parking import is_infrared
from yolo_personn.services.tracker import MOVING_TTL, Track

log = logging.getLogger(__name__)

ANIMAL = 0.25
PERSON = 0.1

SAME_IOU = 0.3
CLEAR_ANIMAL = 0.5
CLEAR_PERSON = 0.6
DOUBT_S = 10.0  # après un animal, seule une personne nette est crue au même endroit
ASK_AGAIN_S = 0.5


class AnimalCheck(Protocol):
    def label(self, photo: np.ndarray) -> str | None:
        """Nom de l'animal vu à la place d'une personne, sinon None."""

    def detect(self, image: np.ndarray) -> list[Detection]: ...


class ModelCheck:
    def __init__(self, detector: Detector):
        self._detector = detector

    def detect(self, image: np.ndarray) -> list[Detection]:
        return self._detector.detect(image, PERSON)

    def label(self, photo: np.ndarray) -> str | None:
        try:
            found = self.detect(photo)
        except Exception:
            log.exception("second avis impossible, la photo reste celle d'une personne")
            return None
        animals = [d for d in found if d.category is Category.ANIMAL and d.confidence >= ANIMAL]
        if not animals or any(d.category is Category.PERSON for d in found):
            return None
        return max(animals, key=lambda d: d.confidence).label


class PersonConfirm:
    """Avant une alerte : le modèle précis voit-il quelqu'un, même à peine, là où une personne est suivie ?

    Des gouttes éclairées sur l'objectif trompent le petit modèle ; le précis n'y voit rien.
    """

    def __init__(self, check: AnimalCheck):
        self._check = check
        self._asked = float("-inf")

    def sure(self, image: np.ndarray, people: list[Box], ts: float) -> bool:
        if not people or ts - self._asked < ASK_AGAIN_S:
            return False
        self._asked = ts
        try:
            found = self._check.detect(image)
        except Exception:  # sans avis possible, mieux vaut une alerte de trop
            log.exception("second avis impossible, l'alerte est envoyée")
            return True
        return any(d.category is Category.PERSON and d.box.iou(b) >= SAME_IOU for d in found for b in people)


class PersonFilter:
    """Écarte, pour une caméra, les « personnes » suivies qui sont nettement un animal.

    Ce modèle est lent : il n'est consulté qu'au moment d'annoncer quelqu'un, puis tant qu'il y voit
    un animal.
    """

    def __init__(self, check: AnimalCheck):
        self._check = check
        self._people: dict[int, float] = {}  # personnes admises -> dernière vue
        self._refused: dict[int, float] = {}  # -> dernier avis
        self._doubts: list[tuple[Box, float]] = []

    def keep(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Track]:
        self._forget(ts)
        found: list[Detection] | None = None
        refused = set()
        for track in tracks:
            if track.category is not Category.PERSON:
                continue
            if track.id not in self._people and not is_infrared(image):
                if ts - self._refused.get(track.id, float("-inf")) >= ASK_AGAIN_S:
                    if found is None:
                        found = self._look(image)
                    if not self._is_person(track.box, found, ts):
                        self._refused[track.id] = ts
                if track.id in self._refused and self._refused[track.id] + ASK_AGAIN_S > ts:
                    refused.add(track.id)
                    continue
            self._people[track.id] = ts
            self._refused.pop(track.id, None)
        return [t for t in tracks if t.id not in refused]

    def _look(self, image: np.ndarray) -> list[Detection]:
        try:
            return self._check.detect(image)
        except Exception:  # sans avis possible, la personne est annoncée
            log.exception("second avis impossible, la personne est annoncée")
            return []

    def _forget(self, ts: float) -> None:
        self._people = {i: at for i, at in self._people.items() if ts - at <= MOVING_TTL}
        self._refused = {i: at for i, at in self._refused.items() if ts - at <= DOUBT_S}
        self._doubts = [(box, at) for box, at in self._doubts if ts - at <= DOUBT_S]

    def _is_person(self, box: Box, found: list[Detection], ts: float) -> bool:
        def best(category: Category) -> float:
            same = (d.confidence for d in found if d.category is category and d.box.iou(box) >= SAME_IOU)
            return max(same, default=0.0)

        person = best(Category.PERSON)
        if person >= CLEAR_PERSON:
            self._doubts = [d for d in self._doubts if d[0].iou(box) < SAME_IOU]
            return True
        if person < PERSON and best(Category.ANIMAL) >= CLEAR_ANIMAL:
            self._doubts.append((box, ts))
            return False
        return not any(b.iou(box) >= SAME_IOU for b, _ in self._doubts)

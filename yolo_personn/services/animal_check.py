"""Second avis sur une « personne » : un modèle plus précis y voit-il un animal, ou rien du tout ?

De près ou de dos, un chien est parfois lu « personne ». Mais ce modèle prend aussi parfois une vraie personne
penchée, ou vue de nuit, pour un animal : dans le doute, la personne est gardée.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Box, Category, Detection
from yolo_personn.services.detector import Detector
from yolo_personn.services.parking import is_infrared
from yolo_personn.services.pet_check import PetCheck
from yolo_personn.services.tracker import MOVING_TTL, Track

log = logging.getLogger(__name__)

ANIMAL = 0.25
PERSON = 0.1

SAME_IOU = 0.3
CLEAR_ANIMAL = 0.5
CLEAR_PERSON = 0.6
DOUBT_S = 10.0  # après un animal, seule une personne nette est crue au même endroit
ASK_AGAIN_S = 0.5
# Refusée depuis un moment : sans doute un objet, et chaque avis coûte du calcul.
LONG_REFUSED_S = 5.0
ASK_RARELY_S = 2.0
# Un seau pris pour une personne : son cadre ne varie pas et le modèle précis n'y voit jamais personne.
# L'un sans l'autre arrive aussi aux vraies personnes, assises ou penchées.
STEADY_IOU = 0.85
STEADY_S = 10.0
STEADY_ASK_S = 2.0
MISSES = 5
OBJECT_ASK_S = 30.0
OBJECT_TTL = 86400.0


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


class _Opinion:
    """Avis sur une image, demandé une fois au plus."""

    def __init__(self, check: AnimalCheck, image: np.ndarray):
        self._check, self.image = check, image
        self.infrared = is_infrared(image)

    @cached_property
    def found(self) -> list[Detection] | None:
        try:
            return self._check.detect(self.image)
        except Exception:  # sans avis possible, la personne est annoncée
            log.exception("second avis impossible, la personne est annoncée")
            return None

    def maybe_someone(self, box: Box, score: float = PERSON) -> bool:
        """Vrai aussi sans avis."""
        return self.found is None or any(
            d.category is Category.PERSON and d.confidence >= score and d.box.iou(box) >= SAME_IOU
            for d in self.found
        )


@dataclass(slots=True)
class _Steady:
    """Personne admise dont le cadre ne bouge pas."""

    box: Box
    since: float
    asked: float = float("-inf")
    misses: int = 0


@dataclass(slots=True)
class _Object:
    box: Box
    seen: float
    asked: float


class PersonFilter:
    """Écarte, pour une caméra, les « personnes » suivies qui sont nettement un animal, ou un objet.

    Ce modèle est lent : il n'est consulté qu'au moment d'annoncer quelqu'un, tant qu'il y voit un animal,
    puis de temps en temps si la personne reste figée.

    `confirm` : plus strict, une personne n'est admise que si ce modèle la voit aussi, avec `score` au moins.
    `pet` : et que si elle ne ressemble pas à l'animal de la maison, qui trompe aussi ce modèle.
    """

    def __init__(
        self,
        check: AnimalCheck,
        confirm: bool = False,
        score: float = PERSON,
        pet: PetCheck | None = None,
    ):
        self._check = check
        self._confirm = confirm
        self._score = score
        self._pet = pet
        self._people: dict[int, float] = {}  # personnes admises -> dernière vue
        self._refused: dict[int, tuple[float, float]] = {}  # -> premier et dernier avis
        self._doubts: list[tuple[Box, float]] = []
        self._steady: dict[int, _Steady] = {}
        self._objects: list[_Object] = []

    def keep(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Track]:
        self._forget(ts)
        people = [t for t in tracks if t.category is Category.PERSON]
        if not people:
            return tracks
        opinion = _Opinion(self._check, image)
        if opinion.infrared:  # ce modèle y est trop peu sûr
            self._steady = {}
            if not self._confirm:
                self._people |= {t.id: ts for t in people}
                return tracks
        refused = {t.id for t in people if not self._admits(t, opinion, ts)}
        return [t for t in tracks if t.id not in refused]

    def _admits(self, track: Track, opinion: _Opinion, ts: float) -> bool:
        if self._is_object(track.box, opinion, ts):
            self._people.pop(track.id, None)
            return False
        if track.id not in self._people:
            first, last = self._refused.get(track.id, (ts, float("-inf")))
            if ts - last < (ASK_RARELY_S if last - first >= LONG_REFUSED_S else ASK_AGAIN_S):
                return False
            if not self._is_someone(track.box, opinion, ts):
                self._refused[track.id] = (first, ts)
                return False
        elif not opinion.infrared and self._never_seen(track, opinion, ts):
            log.info("personne immobile jamais confirmée : c'est un objet")
            self._objects.append(_Object(track.box, ts, ts))
            del self._people[track.id], self._steady[track.id]
            return False
        self._people[track.id] = ts
        self._refused.pop(track.id, None)
        return True

    def _never_seen(self, track: Track, opinion: _Opinion, ts: float) -> bool:
        steady = self._steady.get(track.id)
        if steady is None or steady.box.iou(track.box) < STEADY_IOU:
            self._steady[track.id] = _Steady(track.box, ts)
            return False
        if ts - steady.since < STEADY_S or ts - steady.asked < STEADY_ASK_S:
            return False
        steady.asked = ts
        if opinion.maybe_someone(track.box):
            self._steady[track.id] = _Steady(track.box, ts)
            return False
        steady.misses += 1
        return steady.misses >= MISSES

    def _is_object(self, box: Box, opinion: _Opinion, ts: float) -> bool:
        """Objet déjà reconnu, à la même place. Reposer parfois la question : quelqu'un a pu s'y mettre."""
        known = next((o for o in self._objects if o.box.iou(box) >= STEADY_IOU), None)
        if known is None:
            return False
        known.seen = ts
        if ts - known.asked >= OBJECT_ASK_S:
            known.asked = ts
            if opinion.maybe_someone(box):
                self._objects.remove(known)
                return False
        return True

    def _forget(self, ts: float) -> None:
        self._people = {i: at for i, at in self._people.items() if ts - at <= MOVING_TTL}
        self._refused = {i: asked for i, asked in self._refused.items() if ts - asked[1] <= DOUBT_S}
        self._doubts = [(box, at) for box, at in self._doubts if ts - at <= DOUBT_S]
        self._steady = {i: s for i, s in self._steady.items() if i in self._people}
        self._objects = [o for o in self._objects if ts - o.seen <= OBJECT_TTL]

    def _is_someone(self, box: Box, opinion: _Opinion, ts: float) -> bool:
        if self._confirm:
            seen = opinion.maybe_someone(box, self._score)
            return seen and not (self._pet and self._pet.is_pet(opinion.image, box))
        return self._is_person(box, opinion.found or [], ts)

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

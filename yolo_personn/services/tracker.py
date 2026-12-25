"""Suivi des objets d'une caméra : confirmation sur plusieurs images et repérage de l'immobilité."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count
from statistics import median

from yolo_personn.models.domain import Box, Category, Detection

MIN_IOU = 0.3
REACH = 2.0  # déplacement maximal entre deux images, en tailles d'objet
SCALE = 2.0  # écart de taille maximal pour une association par distance
MOVE_RATIO = 0.35  # déplacement, en part de la taille, à partir duquel l'objet a bougé
MOVE_MIN_PX = 8.0
MOVE_SCALE = 1.4  # un objet qui s'approche de face grandit sans changer de place
PENDING_TTL = 1.5
MOVING_TTL = 5.0
STILL_TTL = 300.0  # un objet garé, détecté par intermittence, garde son ancrage
# Un objet pris pour une personne garde un cadre identique ; une vraie personne, même debout, le fait varier.
FROZEN_IOU = 0.78
SURE = 0.6  # reconnue aussi nettement, une personne compte même figée
FROZEN_S = 10.0
# Reflet de lampe dans l'objectif : reconnu parfois nettement, mais plus immobile encore.
GLARE_IOU = 0.88
GLARE_SURE = 0.85
DECOY_TTL = 86400.0
# Un animal coupé par le bord de l'image est parfois lu « personne ».
ANIMAL_MEMORY_S = 5.0
# Couché, il peut l'être plus longtemps, mais son cadre reste à la même place.
LYING_MEMORY_S = 30.0
LYING_IOU = 0.5
LYING_SCALE = 1.5


_ids = count(1)


def _median_box(boxes: list[Box]) -> Box:
    return Box(*(median(getattr(b, side) for b in boxes) for side in ("x1", "y1", "x2", "y2")))


def _scale(a: Box, b: Box) -> float:
    small, large = sorted((a.size, b.size))
    return large / small if small > 0 else float("inf")


@dataclass(slots=True, eq=False)
class Track:
    category: Category
    last_ts: float
    hits: int = 0
    moved: bool = False
    confidence: float = 0.0
    anchor: Box | None = None
    anchor_ts: float = 0.0
    boxes: deque[Box] = field(default_factory=lambda: deque(maxlen=3))
    labels: Counter[str] = field(default_factory=Counter)
    id: int = field(default_factory=lambda: next(_ids))
    first: Box | None = None
    first_ts: float = 0.0
    frozen: bool = True  # cadre inchangé depuis le début et jamais reconnu nettement
    seen_as_itself: float = 0.0  # dernière lecture dans sa propre catégorie
    box_as_itself: Box | None = None

    @property
    def box(self) -> Box:
        return self.boxes[-1]

    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0]

    def add(self, detection: Detection, ts: float, rest_after_s: float, glare: bool = False) -> None:
        self.hits += 1
        self.last_ts = ts
        if self.first is None:
            self.first, self.first_ts = detection.box, ts
        same = self.first.iou(detection.box)
        sure = detection.confidence >= SURE
        if glare and same >= GLARE_IOU and detection.confidence < GLARE_SURE:
            sure = False
        if sure or same < FROZEN_IOU:
            self.frozen = False
        if detection.category is self.category:
            self.seen_as_itself, self.box_as_itself = ts, detection.box
        self.confidence = detection.confidence
        self.boxes.append(detection.box)
        if detection.category is self.category:
            self.labels[detection.label] += 1
        if self.hits < 3:
            return
        current = _median_box(list(self.boxes))
        if self.anchor is None:
            self.anchor, self.anchor_ts = self.box, ts
            self.moved = self._crossing()
            return
        reach = max(MOVE_RATIO * self.anchor.size, MOVE_MIN_PX)
        if current.distance(self.anchor) > reach or _scale(current, self.anchor) > MOVE_SCALE:
            self.moved = True
            self.anchor, self.anchor_ts = current, ts
        elif ts - self.anchor_ts > rest_after_s:
            self.moved = False

    def _crossing(self) -> bool:
        """Objet rapide : chaque image l'éloigne davantage de la première.

        Deux voitures garées détectées tour à tour font un seul saut, pas une progression.
        """
        first, second, third = self.boxes
        total = first.distance(third)
        return total > max(MOVE_RATIO * first.size, MOVE_MIN_PX) and total > 1.3 * max(
            first.distance(second), second.distance(third)
        )


class Tracker:
    def __init__(self, min_hits: int = 3, rest_after_s: float = 120.0, steady_glare: bool = False):
        self._glare = steady_glare
        self._min_hits = min_hits
        self._rest_after_s = rest_after_s
        self._tracks: list[Track] = []
        self._decoys: list[tuple[Box, float]] = []  # objets fixes pris pour une personne

    def _confirmed(self, track: Track) -> bool:
        return track.hits >= self._min_hits

    @property
    def pending(self) -> bool:
        """Un objet attend sa confirmation : l'image suivante doit être analysée."""
        return any(not self._confirmed(t) for t in self._tracks)

    def animals(self, ts: float) -> list[Track]:
        """Animaux vus sur cette image, même couchés."""
        return [
            t
            for t in self._tracks
            if t.category is Category.ANIMAL and self._confirmed(t) and t.last_ts == ts
        ]

    def reset_scene(self) -> None:
        """La caméra a tourné ou l'éclairage a basculé : les ancrages ne valent plus rien."""
        self._tracks = [t for t in self._tracks if t.category is Category.PERSON]
        self._decoys = []

    def _score(self, track: Track, detection: Detection) -> float:
        """Plus de 1 : recouvrement ; entre 0 et 1 : proximité ; 0 : objets différents."""
        if track.category is not detection.category:
            return 0.0
        overlap = track.box.iou(detection.box)
        if overlap >= MIN_IOU:
            return 1 + overlap
        still = track.anchor is not None and not track.moved
        if still or _scale(track.box, detection.box) > SCALE:
            return 0.0  # sinon deux voitures garées côte à côte passeraient pour une voiture qui bouge
        return max(0.0, 1 - track.box.distance(detection.box) / (REACH * track.box.size))

    def _expired(self, track: Track, ts: float) -> bool:
        if not self._confirmed(track):
            ttl = PENDING_TTL
        elif track.moved or track.category is Category.PERSON:
            ttl = MOVING_TTL
        else:
            ttl = STILL_TTL
        return ts - track.last_ts > ttl

    def _forget_expired(self, ts: float) -> None:
        expired = [t for t in self._tracks if self._expired(t, ts)]
        self._tracks = [t for t in self._tracks if t not in expired]
        self._decoys = [(box, at) for box, at in self._decoys if ts - at < DECOY_TTL]
        for track in expired:
            if track.category is Category.PERSON and track.frozen and self._confirmed(track):
                self._decoys = [d for d in self._decoys if d[0].iou(track.box) < FROZEN_IOU]
                self._decoys.append((track.box, ts))

    def _counts(self, track: Track, ts: float) -> bool:
        if not self._confirmed(track):
            return False
        if track.category is not Category.PERSON:
            return track.moved
        if not track.frozen:
            return True
        known = any(box.iou(track.box) >= FROZEN_IOU for box, _ in self._decoys)
        return not known and ts - track.first_ts >= FROZEN_S

    @staticmethod
    def _may_be_misread(track: Track, box: Box, ts: float) -> bool:
        """Limité dans le temps : une vraie personne arrivée au même endroit doit être signalée."""
        age, last = ts - track.seen_as_itself, track.box_as_itself
        if age <= ANIMAL_MEMORY_S:
            return True
        lying = last is not None and last.iou(box) >= LYING_IOU and _scale(last, box) <= LYING_SCALE
        return lying and age <= LYING_MEMORY_S

    def _misread_animal(self, detection: Detection, ts: float) -> Track | None:
        """Animal en mouvement dont cette « personne » prolonge le trajet."""
        if detection.category is not Category.PERSON:
            return None
        people = [t for t in self._tracks if t.category is Category.PERSON and self._confirmed(t)]
        if any(t.box.iou(detection.box) >= MIN_IOU for t in people):
            return None
        for track in self._tracks:
            if (
                track.category is Category.ANIMAL
                and self._confirmed(track)
                and track.moved
                and self._may_be_misread(track, detection.box, ts)
                and track.box.iou(detection.box) >= MIN_IOU
                and _scale(track.box, detection.box) <= SCALE
            ):
                return track
        return None

    def update(self, detections: list[Detection], ts: float) -> list[Track]:
        """Rend les objets vus sur cette image qui comptent comme une présence."""
        self._forget_expired(ts)
        pairs = sorted(
            (
                (score, i, j)
                for i, track in enumerate(self._tracks)
                for j, detection in enumerate(detections)
                if (score := self._score(track, detection)) > 0
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        seen: list[Track] = []
        for _, i, j in pairs:
            if i in used_tracks or j in used_detections:
                continue
            used_tracks.add(i)
            used_detections.add(j)
            self._tracks[i].add(detections[j], ts, self._rest_after_s, self._glare)
            seen.append(self._tracks[i])
        for j, detection in enumerate(detections):
            if j not in used_detections:
                animal = self._misread_animal(detection, ts)
                if animal is not None:
                    if animal not in seen:
                        animal.add(detection, ts, self._rest_after_s)
                        seen.append(animal)
                    continue
                track = Track(detection.category, ts)
                track.add(detection, ts, self._rest_after_s, self._glare)
                self._tracks.append(track)
                seen.append(track)
        return [t for t in seen if self._counts(t, ts)]

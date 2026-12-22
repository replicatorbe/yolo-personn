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


_ids = count(1)


def _median_box(boxes: list[Box]) -> Box:
    return Box(*(median(getattr(b, side) for b in boxes) for side in ("x1", "y1", "x2", "y2")))


def _scale(a: Box, b: Box) -> float:
    small, large = sorted((a.size, b.size))
    return large / small if small > 0 else float("inf")


@dataclass(slots=True)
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

    @property
    def box(self) -> Box:
        return self.boxes[-1]

    @property
    def label(self) -> str:
        return self.labels.most_common(1)[0][0]

    def add(self, detection: Detection, ts: float, rest_after_s: float) -> None:
        self.hits += 1
        self.last_ts = ts
        self.confidence = detection.confidence
        self.boxes.append(detection.box)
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
    def __init__(self, min_hits: int = 3, rest_after_s: float = 120.0):
        self._min_hits = min_hits
        self._rest_after_s = rest_after_s
        self._tracks: list[Track] = []

    def _confirmed(self, track: Track) -> bool:
        return track.hits >= self._min_hits

    @property
    def pending(self) -> bool:
        """Un objet attend sa confirmation : l'image suivante doit être analysée."""
        return any(not self._confirmed(t) for t in self._tracks)

    def reset_scene(self) -> None:
        """La caméra a tourné ou l'éclairage a basculé : les ancrages ne valent plus rien."""
        self._tracks = [t for t in self._tracks if t.category is Category.PERSON]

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

    def update(self, detections: list[Detection], ts: float) -> list[Track]:
        """Rend les objets vus sur cette image qui comptent comme une présence."""
        self._tracks = [t for t in self._tracks if not self._expired(t, ts)]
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
            self._tracks[i].add(detections[j], ts, self._rest_after_s)
            seen.append(self._tracks[i])
        for j, detection in enumerate(detections):
            if j not in used_detections:
                track = Track(detection.category, ts)
                track.add(detection, ts, self._rest_after_s)
                self._tracks.append(track)
                seen.append(track)
        return [t for t in seen if self._confirmed(t) and (t.moved or t.category is Category.PERSON)]

"""Choisit la meilleure photo de chaque objet suivi."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yolo_personn.models.domain import Box, Category, Sighting
from yolo_personn.services.tracker import MOVING_TTL, Track

GONE_S = MOVING_TTL + 1  # au-delà, le suivi ne peut plus retrouver l'objet : une seule photo par passage
MARGIN = 0.25
EDGE_PENALTY = 0.4  # objet coupé par le bord de l'image
SAME_PLACE_IOU = 0.5  # un animal vu là où était la « personne » : c'était lui
SAME_PLACE_S = 3.0
SLIVER_HEIGHT = 0.2  # part de l'image : une personne tout près de la caméra est bien plus haute
SLIVER = 1.3  # largeur / hauteur : forme plate qui dépasse du bas de l'image (dos d'un animal)

BOTTOM = 0.01  # part de l'image : le cadre s'arrête parfois à quelques pixels du bord


@dataclass(slots=True)
class _Session:
    sighting: Sighting
    score: float
    image: np.ndarray
    box: Box  # dernière position
    hidden: bool = False
    sliver: bool = False  # rien d'autre n'a été vu : photo inutile


def _is_sliver(track: Track, height: int) -> bool:
    box = track.box
    tall = box.y2 - box.y1
    flat = box.x2 - box.x1 > SLIVER * tall and tall < SLIVER_HEIGHT * height
    return track.category is Category.PERSON and flat and box.y2 >= height * (1 - BOTTOM)


def _score(box: Box, confidence: float, width: int, height: int) -> float:
    cut = box.x1 <= 2 or box.y1 <= 2 or box.x2 >= width - 2 or box.y2 >= height - 2
    return box.area * confidence * (EDGE_PENALTY if cut else 1.0)


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    height, width = image.shape[:2]
    dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
    x1, x2 = max(0, int(box.x1 - dx)), min(width, int(box.x2 + dx))
    y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
    return image[y1:y2, x1:x2].copy()  # copie : ne pas retenir l'image entière en mémoire


class PhotoCollector:
    def __init__(self, camera_id: str, categories: list[Category]):
        self._camera_id = camera_id
        self._categories = set(categories)
        self._sessions: dict[int, _Session] = {}

    def update(
        self, image: np.ndarray, tracks: list[Track], ts: float, animals: list[Track] | None = None
    ) -> list[tuple[Sighting, np.ndarray]]:
        """`animals` : animaux visibles, y compris immobiles."""
        height, width = image.shape[:2]
        self._hide_animals(animals or [], ts)
        for track in tracks:
            if track.category not in self._categories:
                continue
            score = _score(track.box, track.confidence, width, height)
            session = self._sessions.get(track.id)
            if session is None:
                sighting = Sighting(self._camera_id, track.category, track.label, track.confidence, ts, ts)
                self._sessions[track.id] = _Session(
                    sighting, score, _crop(image, track.box), track.box, sliver=_is_sliver(track, height)
                )
                continue
            sighting, session.box = session.sighting, track.box
            session.sliver = session.sliver and _is_sliver(track, height)
            sighting.ended_at, sighting.label = ts, track.label
            sighting.confidence = max(sighting.confidence, track.confidence)
            if score > session.score * 1.1:
                session.score, session.image = score, _crop(image, track.box)
        gone = [k for k, s in self._sessions.items() if ts - s.sighting.ended_at > GONE_S]
        return self._finish(gone)

    def _hide_animals(self, animals: list[Track], ts: float) -> None:
        for session in self._sessions.values():
            if session.sighting.category is not Category.PERSON:
                continue
            for animal in animals:
                for box, at in ((animal.first, animal.first_ts), (animal.box, ts)):
                    near = abs(at - session.sighting.ended_at) <= SAME_PLACE_S
                    if near and box.iou(session.box) >= SAME_PLACE_IOU:
                        session.hidden = True

    def hide(self, track_id: int) -> None:
        """Voiture déjà garée : pas de photo, sauf si elle part ensuite."""
        if track_id in self._sessions:
            self._sessions[track_id].hidden = True

    def attach(self, track_id: int, passage_id: str) -> None:
        if track_id in self._sessions:
            self._sessions[track_id].sighting.passage_id = passage_id
            self._sessions[track_id].hidden = False

    def _finish(self, keys: list[int]) -> list[tuple[Sighting, np.ndarray]]:
        sessions = [self._sessions.pop(k) for k in keys]
        return [(s.sighting, s.image) for s in sessions if not (s.hidden or s.sliver)]

    def close(self) -> list[tuple[Sighting, np.ndarray]]:
        return self._finish(list(self._sessions))

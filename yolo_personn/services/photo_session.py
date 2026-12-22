"""Choisit la meilleure photo de chaque objet suivi."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yolo_personn.models.domain import Box, Category, Sighting
from yolo_personn.services.tracker import MOVING_TTL, Track

GONE_S = MOVING_TTL + 1  # au-delà, le suivi ne peut plus retrouver l'objet : une seule photo par passage
MARGIN = 0.25
EDGE_PENALTY = 0.4  # objet coupé par le bord de l'image


@dataclass(slots=True)
class _Session:
    sighting: Sighting
    score: float
    image: np.ndarray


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

    def update(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[tuple[Sighting, np.ndarray]]:
        height, width = image.shape[:2]
        for track in tracks:
            if track.category not in self._categories:
                continue
            score = _score(track.box, track.confidence, width, height)
            session = self._sessions.get(track.id)
            if session is None:
                sighting = Sighting(self._camera_id, track.category, track.label, track.confidence, ts, ts)
                self._sessions[track.id] = _Session(sighting, score, _crop(image, track.box))
                continue
            sighting = session.sighting
            sighting.ended_at, sighting.label = ts, track.label
            sighting.confidence = max(sighting.confidence, track.confidence)
            if score > session.score * 1.1:
                session.score, session.image = score, _crop(image, track.box)
        gone = [k for k, s in self._sessions.items() if ts - s.sighting.ended_at > GONE_S]
        return [self._finish(k) for k in gone]

    def attach(self, track_id: int, passage_id: str) -> None:
        if track_id in self._sessions:
            self._sessions[track_id].sighting.passage_id = passage_id

    def _finish(self, key: int) -> tuple[Sighting, np.ndarray]:
        session = self._sessions.pop(key)
        return session.sighting, session.image

    def close(self) -> list[tuple[Sighting, np.ndarray]]:
        return [self._finish(k) for k in list(self._sessions)]

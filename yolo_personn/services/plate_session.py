"""Rassemble les lectures de chaque véhicule suivi et rend une seule plaque par passage."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.plates import Passage, PlateReading, compatible, vote
from yolo_personn.services.plate_reader import PlateReader
from yolo_personn.services.tracker import Track

GONE_S = 2.0
SURE_READINGS = 5  # plaque complète et assez de lectures : publiée sans attendre le départ
REPEAT_S = 60.0  # un véhicule perdu puis retrouvé par le suivi reste le même passage
MARGIN = 0.05


@dataclass(slots=True)
class _Session:
    track_id: int
    last_ts: float
    readings: list[PlateReading] = field(default_factory=list)
    done: bool = False


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    height, width = image.shape[:2]
    dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
    x1, x2 = max(0, int(box.x1 - dx)), min(width, int(box.x2 + dx))
    y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
    return image[y1:y2, x1:x2]


class PlateCollector:
    def __init__(self, camera_id: str, reader: PlateReader, min_width: float, formats: list[str]):
        self._camera_id = camera_id
        self._reader = reader
        self._min_width = min_width
        self._formats = formats
        self._sessions: dict[int, _Session] = {}
        self._recent: list[Passage] = []

    def reset_scene(self) -> None:
        """Rien à oublier : le suivi, qui fournit les objets, est déjà réinitialisé."""

    def photo(self, passage: Passage) -> None:
        """Aucune : la photo du véhicule suivi est choisie par PhotoCollector."""

    def update(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Passage]:
        """`tracks` : objets confirmés et en mouvement sur cette image."""
        passages = []
        for track in tracks:
            if track.category is not Category.VEHICLE:
                continue
            session = self._sessions.setdefault(track.id, _Session(track.id, ts))
            session.last_ts = ts
            if session.done or track.box.x2 - track.box.x1 < self._min_width:
                continue
            reading = self._reader.read(_crop(image, track.box))
            if reading is None or reading.width < self._min_width:
                continue
            session.readings.append(reading)
            passages += self._conclude(session, final=False)
        for key, session in list(self._sessions.items()):
            if ts - session.last_ts > GONE_S:
                del self._sessions[key]
                passages += self._conclude(session, final=True)
        return passages

    def close(self) -> list[Passage]:
        sessions, self._sessions = list(self._sessions.values()), {}
        return [p for s in sessions for p in self._conclude(s, final=True)]

    def _conclude(self, session: _Session, final: bool) -> list[Passage]:
        if session.done:
            return []
        result = vote(session.readings, self._formats)
        if result is None or not (final or (result.complete and result.readings >= SURE_READINGS)):
            return []
        session.done = True
        ts = session.last_ts
        self._recent = [p for p in self._recent if ts - p.seen_at < REPEAT_S]
        if any(compatible(p.plate, result.plate) for p in self._recent):
            return []
        passage = Passage(self._camera_id, ts, result.plate, result.confidence, result.readings)
        passage.track_id = session.track_id
        self._recent.append(passage)
        return [passage]

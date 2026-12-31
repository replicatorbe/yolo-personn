"""Rassemble les lectures de chaque véhicule suivi et rend une seule plaque par passage."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.parking import ParkedPlates
from yolo_personn.models.plates import Passage, PlateReading, compatible, vote
from yolo_personn.services.plate_reader import PlateReader
from yolo_personn.services.tracker import Track

GONE_S = 2.0
SURE_READINGS = 5  # plaque complète et assez de lectures : publiée sans attendre le départ
REPEAT_S = 60.0  # un véhicule perdu puis retrouvé par le suivi reste le même passage
MARGIN = 0.05
EDGE = 2  # pixels : une plaque coupée par le bord perd des caractères et passerait pour une autre
# La plaque d'une voiture garée peut apparaître dans le cadre d'une voiture qui passe devant.
VEHICLE_MOVED = 0.4  # déplacement du cadre du véhicule, en largeurs de plaque
PLATE_STILL = 0.1
# Un véhicule arrêté montre toujours la même chose : le relire à chaque image ralentirait toutes les caméras.
STOPPED_IOU = 0.9
STOPPED_S = 3.0
READ_STOPPED_S = 1.0


@dataclass(slots=True)
class _Session:
    track_id: int
    last_ts: float
    readings: list[PlateReading] = field(default_factory=list)
    places: list[tuple[Box, Box]] = field(default_factory=list)  # (véhicule, plaque) dans l'image
    done: bool = False
    # dernière lecture utile : une fois garé, le véhicule reste suivi bien après
    read_at: float = float("-inf")
    tried_at: float = float("-inf")
    stop: tuple[Box, float] | None = None  # où et depuis quand il est arrêté

    def stopped(self, ts: float) -> bool:
        return self.stop is not None and ts - self.stop[1] > STOPPED_S

    def due(self, box: Box, ts: float) -> bool:
        """Faut-il lire cette image ?"""
        if self.stop is None or self.stop[0].iou(box) < STOPPED_IOU:
            self.stop = box, ts
        if self.stopped(ts) and ts - self.tried_at < READ_STOPPED_S:
            return False
        self.tried_at = ts
        return True


def _area(image: np.ndarray, box: Box) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
    x1, x2 = max(0, int(box.x1 - dx)), min(width, int(box.x2 + dx))
    y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
    return x1, y1, x2, y2


def _spread(values: list[float]) -> float:
    return max(values) - min(values)


def _still(places: list[tuple[Box, Box]]) -> bool:
    """Vrai si la plaque est restée au même endroit de l'image."""
    if not places:
        return False
    plates = [p for _, p in places]
    # une plaque qui se découvre peu à peu change de taille, mais garde un bord en place
    travel = max(
        min(_spread([getattr(p, side) for p in plates]) for side in sides)
        for sides in (("x1", "x2"), ("y1", "y2"))
    )
    return travel < PLATE_STILL * max(p.x2 - p.x1 for p in plates)


def _foreign(places: list[tuple[Box, Box]]) -> bool:
    """Vrai si la plaque ne bouge pas alors que le cadre du véhicule bouge."""
    if len(places) < 2 or not _still(places):
        return False
    vehicles, plates = zip(*places, strict=True)
    width = max(p.x2 - p.x1 for p in plates)
    vehicle = max(_spread([getattr(v, side) for v in vehicles]) for side in ("x1", "y1", "x2", "y2"))
    return vehicle > VEHICLE_MOVED * width


class PlateCollector:
    def __init__(
        self,
        camera_id: str,
        reader: PlateReader,
        min_width: float,
        formats: list[str],
        parked: ParkedPlates | None = None,
    ):
        self._camera_id = camera_id
        self._reader = reader
        self._min_width = min_width
        self._formats = formats
        self._parked = parked or ParkedPlates()
        self.parked_tracks: set[int] = set()  # voitures garées reconnues à la dernière image
        self._sessions: dict[int, _Session] = {}
        self._recent: list[Passage] = []

    def reset_scene(self) -> None:
        """Rien à oublier : le suivi, qui fournit les objets, est déjà réinitialisé."""

    def photo(self, passage: Passage) -> None:
        """Aucune : la photo du véhicule suivi est choisie par PhotoCollector."""

    def update(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Passage]:
        """`tracks` : objets confirmés et en mouvement sur cette image."""
        passages = []
        self.parked_tracks = set()
        for track in tracks:
            if track.category is not Category.VEHICLE:
                continue
            session = self._sessions.setdefault(track.id, _Session(track.id, ts))
            session.last_ts = ts
            if not session.done:
                self._read(session, image, track.box, ts)
                passages += self._conclude(session, final=False, stopped=session.stopped(ts))
        for key, session in list(self._sessions.items()):
            if ts - session.last_ts > GONE_S:
                del self._sessions[key]
                passages += self._conclude(session, final=True)
        return passages

    def _read(self, session: _Session, image: np.ndarray, box: Box, ts: float) -> None:
        if box.x2 - box.x1 < self._min_width or not session.due(box, ts):
            return
        x1, y1, x2, y2 = _area(image, box)
        reading = self._reader.read(image[y1:y2, x1:x2])
        if reading is None or reading.width < self._min_width:
            return
        if reading.box is not None:
            b = reading.box
            plate = Box(b.x1 + x1, b.y1 + y1, b.x2 + x1, b.y2 + y1)
            if plate.x1 <= EDGE or plate.x2 >= image.shape[1] - EDGE:
                return
            session.places.append((box, plate))
        session.readings.append(reading)
        session.read_at = ts

    def close(self) -> list[Passage]:
        sessions, self._sessions = list(self._sessions.values()), {}
        return [p for s in sessions for p in self._conclude(s, final=True)]

    def _conclude(self, session: _Session, final: bool, stopped: bool = False) -> list[Passage]:
        if session.done:
            return []
        if _foreign(session.places):
            session.readings, session.places = [], []
            return []
        result = vote(session.readings, self._formats)
        if result is None:
            return []
        sure = result.complete and result.readings >= SURE_READINGS
        # voiture de la maison à l'arrêt : inutile d'attendre deux minutes qu'elle compte comme garée
        home = stopped and self._parked.usual(result.plate)
        if not (final or sure or home):
            return []
        if _still(session.places) and result.plate in self._parked:
            # déjà garée : on continue à lire, elle peut partir
            session.readings, session.places = [], []
            self.parked_tracks.add(session.track_id)
            return []
        session.done = True
        ts = session.read_at
        self._recent = [p for p in self._recent if ts - p.seen_at < REPEAT_S]
        if any(compatible(p.plate, result.plate) for p in self._recent):
            return []
        passage = Passage(self._camera_id, ts, result.plate, result.confidence, result.readings)
        passage.track_id = session.track_id
        self._recent.append(passage)
        return [passage]

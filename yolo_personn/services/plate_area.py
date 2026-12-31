"""Lecture de plaque dans une zone fixe, par exemple une place de parking vue du dessus.

Le détecteur de véhicules ne reconnaît pas une voiture vue ainsi : la lecture est déclenchée par un
changement durable de la zone (quelque chose est arrivé), pas par le suivi d'un objet.
"""

from __future__ import annotations

import cv2
import numpy as np

from yolo_personn.config import PlateAreaConfig
from yolo_personn.models.parking import ParkedPlates
from yolo_personn.models.plates import Passage, PlateReading, vote
from yolo_personn.services.plate_reader import PlateReader
from yolo_personn.services.plate_session import SURE_READINGS
from yolo_personn.services.tracker import Track

THUMB = (96, 96)
PIXEL_DELTA = 25
MOVING = 0.04  # part de la zone qui change d'une image à l'autre
CHANGED = 0.15  # part de la zone qui diffère de l'état calme précédent
CALM_S = 2.0
READ_FOR_S = 60.0  # au-delà (nuit), renoncer : une lecture au matin aurait une heure fausse
READ_EVERY_S = 0.4
LOOK_EVERY_S = 30.0  # voiture garée à identifier : la lumière change lentement
LOOKS = 5
ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.count_nonzero(cv2.absdiff(a, b) > PIXEL_DELTA)) / a.size


class PlateAreaCollector:
    parked_tracks: frozenset[int] = frozenset()  # une zone fixe ne suit aucun véhicule

    def __init__(
        self,
        camera_id: str,
        reader: PlateReader,
        min_width: float,
        formats: list[str],
        area: PlateAreaConfig,
        parked: ParkedPlates | None = None,
    ):
        self._camera_id = camera_id
        self._reader = reader
        self._min_width = min_width
        self._formats = formats
        self._area = area
        self._parked = parked or ParkedPlates()
        self._already = self._parked.snapshot()  # voitures garées avant le changement en cours
        self._previous: np.ndarray | None = None
        self._calm: np.ndarray | None = None  # dernier état sans mouvement
        self._moved_at = float("-inf")
        self._moved = False
        self._read_until = float("-inf")
        self._last_read = float("-inf")
        self._readings: list[PlateReading] = []
        self._looks: list[PlateReading] = []
        self._looked = float("-inf")
        self._photo: np.ndarray | None = None
        self._photos: dict[str, np.ndarray] = {}

    def reset_scene(self) -> None:
        """Éclairage ou cadrage changé : le prochain état calme devient la référence, sans passage."""
        self._previous = self._calm = None
        self._moved = False
        self._stop_reading()

    def _stop_reading(self) -> None:
        self._read_until = float("-inf")
        self._readings = []
        self._photo = None

    def photo(self, passage: Passage) -> np.ndarray | None:
        """Image de la zone au moment de la lecture, remise une seule fois."""
        return self._photos.pop(passage.id, None)

    @staticmethod
    def _crop(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = box
        return image[int(y1 * height) : int(y2 * height), int(x1 * width) : int(x2 * width)]

    def _turn(self, crop: np.ndarray) -> np.ndarray:
        return cv2.rotate(crop, ROTATIONS[self._area.rotate]) if self._area.rotate else crop.copy()

    def _look_closely(self, image: np.ndarray) -> PlateReading | None:
        reading = self._reader.read(self._straighten(image))
        return reading if reading is not None and reading.width >= self._min_width else None

    def _straighten(self, image: np.ndarray) -> np.ndarray:
        crop = self._turn(self._crop(image, self._area.read_box or self._area.box))
        if self._area.squeeze < 1:
            size = (round(crop.shape[1] * self._area.squeeze), crop.shape[0])
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        return crop

    def update(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Passage]:
        crop = self._crop(image, self._area.box)
        thumb = cv2.cvtColor(cv2.resize(crop, THUMB, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        previous, self._previous = self._previous, thumb
        if previous is not None and _difference(previous, thumb) > MOVING:
            if not self._moved:
                self._already = self._parked.snapshot()
            self._moved, self._moved_at = True, ts
            self._stop_reading()
            return []
        if ts - self._moved_at < CALM_S:
            return []
        if self._moved and self._calm is not None and _difference(self._calm, thumb) > CHANGED:
            self._read_until = ts + READ_FOR_S  # l'état a changé pour de bon, ce n'est pas un simple passant
        self._moved = False
        self._calm = thumb  # suit aussi la lumière du jour
        return self._read(image, ts)

    def look(self, image: np.ndarray, ts: float) -> str | None:
        """Plaque complète de la voiture garée, sans créer de passage : elle n'arrive pas maintenant."""
        if ts - self._looked < LOOK_EVERY_S:
            return None
        if ts - self._looked > 3 * LOOK_EVERY_S:
            self._looks = []  # une autre voiture a pu prendre la place
        self._looked = ts
        if (reading := self._look_closely(image)) is not None:
            self._looks = [*self._looks, reading][-LOOKS:]
        result = vote(self._looks, self._formats)
        if result is None or not result.complete:
            return None
        self._looks = []
        return result.plate

    def _read(self, image: np.ndarray, ts: float) -> list[Passage]:
        if self._read_until == float("-inf"):
            return []
        if ts > self._read_until:
            return self.close()
        if ts - self._last_read < READ_EVERY_S:
            return []
        self._last_read = ts
        if (reading := self._look_closely(image)) is not None:
            self._readings.append(reading)
            self._photo = self._turn(self._crop(image, self._area.box))
        result = vote(self._readings, self._formats)
        if result is not None and result.complete and result.readings >= SURE_READINGS:
            return self.close()
        return []

    def close(self) -> list[Passage]:
        result, photo = vote(self._readings, self._formats), self._photo
        self._stop_reading()
        if result is None or result.plate in self._already:  # phares, lumière : elle n'est pas arrivée
            return []
        passage = Passage(self._camera_id, self._moved_at, result.plate, result.confidence, result.readings)
        if photo is not None:
            self._photos = {passage.id: photo}
        return [passage]

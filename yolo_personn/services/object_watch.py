"""Dit si un objet connu, une remorque par exemple, est à sa place.

Son contenu change : seuls comptent les contours de quelques parties fixes, comparés à des références.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np

from yolo_personn.config import ConfigError, ObjectConfig
from yolo_personn.models.parking import SpotChange, SpotState
from yolo_personn.models.repository import Repository

log = logging.getLogger(__name__)
SIZE = (960, 540)
ANGLES = (-8, -4, 0, 4, 8)  # l'objet revient rarement droit
BEST_PARTS = 3  # les autres peuvent être cachées
PRESENT, ABSENT = 0.60, 0.50  # entre les deux, ne pas trancher
LANDMARK = 0.55
# Dans l'ombre, la nuit, l'objet ressemble mal à ses références, mais toujours à lui-même un peu plus tôt :
# 0,69 au moins à une demi-heure d'écart, contre 0,18 au plus une fois parti.
UNCHANGED = 0.45
UNCHANGED_REACH = 0.01
ABSENT_UNSEEN = 0.35  # sans image précédente, après un redémarrage : seulement une absence très nette
LANDMARK_REACH = 0.02
EVERY_S = 10.0
ARRIVED_S, LEFT_S = 30.0, 120.0
GAP_S = 60.0
SAVE_EVERY_S = 60.0
RESUME_S = 900.0

Region = tuple[float, float, float, float]


def contours(image: np.ndarray) -> np.ndarray:
    """Relief local, indépendant de la lumière : comparable de jour, de nuit et au soleil."""
    grey = cv2.cvtColor(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.2)
    relief = grey - cv2.GaussianBlur(grey, (0, 0), 8)
    return relief / (np.sqrt(cv2.GaussianBlur(relief**2, (0, 0), 12)) + 2)


def _cut(image: np.ndarray, box: Region, margin: float = 0.0) -> np.ndarray:
    width, height = SIZE
    x1, y1, x2, y2 = box
    left, top = max(0, int((x1 - margin) * width)), max(0, int((y1 - margin) * height))
    return image[top : int(min(1, y2 + margin) * height), left : int(min(1, x2 + margin) * width)]


def _turned(image: np.ndarray, box: Region, angle: float) -> np.ndarray:
    center = (box[0] + box[2]) / 2 * SIZE[0], (box[1] + box[3]) / 2 * SIZE[1]
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    return _cut(cv2.warpAffine(image, matrix, SIZE, borderMode=cv2.BORDER_REFLECT), box)


def _likeness(area: np.ndarray, templates: Sequence[np.ndarray]) -> float:
    return max(float(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED).max()) for t in templates)


class ObjectMatcher:
    def __init__(self, config: ObjectConfig):
        self._reach = config.reach
        self._landmark_box = config.landmark
        images = []
        for path in config.references:
            image = cv2.imread(str(path))
            if image is None:
                raise ConfigError(f"objet {config.id} : image de référence illisible")
            images.append(contours(image))
        self._parts = [(box, [_turned(i, box, a) for i in images for a in ANGLES]) for box in config.parts]
        self._landmark = [_cut(i, config.landmark) for i in images]
        self._last: np.ndarray | None = None  # dernière image où l'objet était là

    def verdict(self, image: np.ndarray) -> tuple[bool | None, float]:
        """Présent, absent, ou None si l'image ne permet pas de le dire ; avec la ressemblance."""
        relief = contours(image)
        scores = sorted(_likeness(_cut(relief, box, self._reach), t) for box, t in self._parts)
        score = float(np.mean(scores[-BEST_PARTS:]))
        if score >= PRESENT:
            self._last = relief
            return True, score
        if self._last is not None and self._unchanged(relief, self._last):
            self._last = relief  # suit la lumière
            return True, score
        limit = ABSENT_UNSEEN if self._last is None else ABSENT
        seen = _likeness(_cut(relief, self._landmark_box, LANDMARK_REACH), self._landmark) >= LANDMARK
        return (False if seen and score <= limit else None), score

    def _unchanged(self, relief: np.ndarray, last: np.ndarray) -> bool:
        scores = sorted(_likeness(_cut(relief, b, UNCHANGED_REACH), [_cut(last, b)]) for b, _ in self._parts)
        return float(np.mean(scores[-BEST_PARTS:])) >= UNCHANGED


class ObjectWatcher:
    def __init__(
        self,
        camera_id: str,
        config: ObjectConfig,
        repository: Repository,
        record: bool = True,
        matcher: ObjectMatcher | None = None,
    ):
        self._camera_id = camera_id
        self._config = config
        self._matcher = matcher or ObjectMatcher(config)
        self._repository = repository
        self._record = record
        self.state: SpotState | None = None
        self._candidate: bool | None = None
        self._candidate_at = 0.0
        self._looked = self._saved = float("-inf")

    def update(self, image: np.ndarray, ts: float) -> SpotState | None:
        """Rend le nouvel état quand il change, sinon None."""
        if ts - self._looked < EVERY_S:
            return None
        gap, self._looked = ts - self._looked > GAP_S, ts
        present, score = self._matcher.verdict(image)
        changed = self._decide(present, score, gap, ts)
        if self._record and self.state is not None and (changed or ts - self._saved >= SAVE_EVERY_S):
            self._saved = ts
            self._repository.save_spot(self._camera_id, self.state, ts)
        return changed

    def _decide(self, present: bool | None, score: float, gap: bool, ts: float) -> SpotState | None:
        if present is None or (self.state is not None and present == self.state.occupied):
            self._candidate = None
            return None
        if present != self._candidate or gap:
            self._candidate, self._candidate_at = present, ts
            return None
        if ts - self._candidate_at < (ARRIVED_S if present else LEFT_S):
            return None
        self._candidate = None
        known = self.state is not None
        since = self._candidate_at if known else None
        if not known and self._record:
            saved = self._repository.spot(self._camera_id, self._config.id)
            if saved is not None and ts - saved.seen <= RESUME_S:
                if saved.occupied == present:
                    since = saved.since
                else:  # parti ou revenu pendant l'arrêt
                    known, since = True, self._candidate_at
        self.state = SpotState(self._config.id, self._config.name, present, since)
        word = "présent" if present else "absent"
        log.info("%s : objet %s %s (ressemblance %.2f)", self._camera_id, self._config.id, word, score)
        if known and self._record:
            change = SpotChange(self._camera_id, self._config.name, present, self._candidate_at)
            self._repository.add_spot_change(change)
        return self.state

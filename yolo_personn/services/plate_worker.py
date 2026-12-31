"""Lit les plaques à côté de la boucle de la caméra.

Une lecture prend plusieurs dixièmes de seconde : faite dans la boucle, elle fait manquer des images au
suivi, justement pendant qu'un véhicule passe.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.plates import Passage
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.tracker import Track

log = logging.getLogger(__name__)
WAITING = 12  # images en attente ; au-delà, l'image n'est pas lue : la plaque arriverait trop tard


@dataclass(frozen=True, slots=True)
class _Seen:
    """Véhicule suivi, tel qu'il était sur cette image : le suivi continue pendant la lecture."""

    id: int
    category: Category
    box: Box


class PlateWorker:
    """Même usage que `PlateCollector`, mais `update` rend la main aussitôt : les passages suivent."""

    def __init__(self, collector: PlateCollector):
        self._collector = collector
        self.parked_tracks: set[int] = set()
        self._parked: set[int] = set()
        self._jobs: deque[tuple[np.ndarray, list[_Seen], float]] = deque()
        self._passages: list[Passage] = []
        self._cond = threading.Condition()
        self._closing = False
        self._thread: threading.Thread | None = None

    def reset_scene(self) -> None:
        self._collector.reset_scene()

    def photo(self, passage: Passage) -> None:
        return self._collector.photo(passage)

    def update(self, image: np.ndarray, tracks: list[Track], ts: float) -> list[Passage]:
        vehicles = [_Seen(t.id, t.category, t.box) for t in tracks if t.category is Category.VEHICLE]
        with self._cond:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="plaques", daemon=True)
                self._thread.start()
            if len(self._jobs) < WAITING:
                self._jobs.append((image, vehicles, ts))
                self._cond.notify()
            self.parked_tracks, self._parked = self._parked, set()
            passages, self._passages = self._passages, []
        return passages

    def close(self) -> list[Passage]:
        """Termine les lectures en attente."""
        with self._cond:
            self._closing = True
            self._cond.notify()
        if self._thread is not None:
            self._thread.join()
        return self._passages + self._collector.close()

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._jobs or self._closing)
                if not self._jobs:
                    return
                job = self._jobs.popleft()
            try:
                passages = self._collector.update(*job)
            except Exception:  # une image illisible ne doit pas arrêter les lectures suivantes
                log.exception("lecture de plaque : image ignorée")
                continue
            with self._cond:
                self._passages += passages
                self._parked |= self._collector.parked_tracks

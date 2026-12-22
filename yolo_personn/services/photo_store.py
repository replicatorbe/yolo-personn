"""Photos sur disque, un dossier par jour, lisibles par le seul propriétaire."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

from yolo_personn.models.domain import Sighting


class PhotoStore:
    def __init__(self, root: Path):
        self._root = root

    def save(self, sighting: Sighting, image: np.ndarray) -> str:
        day = datetime.fromtimestamp(sighting.started_at).date().isoformat()
        folder = self._root / day
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("photo impossible à encoder")
        relative = f"{day}/{sighting.id}.jpg"
        with open(os.open(self._root / relative, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "wb") as file:
            file.write(data.tobytes())
        return relative

    def path(self, relative: str) -> Path:
        return self._root / relative

    def purge(self, relatives: list[str], before: float) -> None:
        for relative in relatives:
            self.path(relative).unlink(missing_ok=True)
        # jours entièrement échus : retire aussi une photo dont la fiche n'aurait pas été enregistrée
        limit = datetime.fromtimestamp(before).date()
        for folder in self._root.glob("????-??-??"):
            try:
                expired = date.fromisoformat(folder.name) < limit
            except ValueError:
                continue
            if expired:
                for photo in folder.glob("*.jpg"):
                    photo.unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()

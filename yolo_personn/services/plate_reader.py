"""Lecture de la plaque d'un véhicule recadré : interface et implémentation fast-alpr."""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Box
from yolo_personn.models.plates import PlateReading, clean


class PlateReader(Protocol):
    def read(self, vehicle: np.ndarray) -> PlateReading | None: ...


class AlprReader:
    """Modèles ouverts, exécutés localement sur processeur."""

    def __init__(self, detector_model: str, ocr_model: str):
        from fast_alpr import ALPR
        from onnxruntime import SessionOptions

        cpu = ["CPUExecutionProvider"]  # le moteur CoreML échoue quand aucune plaque n'est trouvée
        # un seul fil : mesuré plus rapide que plusieurs, et trois fois moins de calcul
        options = SessionOptions()
        options.intra_op_num_threads = 1
        self._alpr = ALPR(
            detector_model=detector_model,
            ocr_model=ocr_model,
            detector_providers=cpu,
            ocr_providers=cpu,
            detector_sess_options=options,
            ocr_sess_options=options,
            ocr_device="cpu",
        )
        self._lock = threading.Lock()

    def read(self, vehicle: np.ndarray) -> PlateReading | None:
        with self._lock:
            results = self._alpr.predict(np.ascontiguousarray(vehicle))
        best: PlateReading | None = None
        for result in results:
            if result.ocr is None or not result.ocr.text:
                continue
            box = result.detection.bounding_box
            width = float(box.x2 - box.x1)
            if best is not None and width <= best.width:
                continue
            position = Box(float(box.x1), float(box.y1), float(box.x2), float(box.y2))
            raw, confidence = result.ocr.text.upper(), result.ocr.confidence
            values = [float(confidence)] * len(raw) if np.ndim(confidence) == 0 else list(confidence)
            kept = [(c, float(p)) for c, p in zip(raw, values, strict=False) if clean(c)]
            best = PlateReading("".join(c for c, _ in kept), tuple(p for _, p in kept), width, position)
        return best

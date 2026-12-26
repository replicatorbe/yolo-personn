"""Détection d'objets : interface et implémentation YOLO."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Box, Category, Detection

log = logging.getLogger(__name__)

VEHICLES = ("bicycle", "car", "motorcycle", "bus", "truck")
# c'est bien un animal, mais trop souvent pas celui annoncé : l'espèce n'est pas gardée
ANIMALS = ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")

LABELS: dict[str, tuple[Category, str]] = {
    "person": (Category.PERSON, "person"),
    **{name: (Category.VEHICLE, name) for name in VEHICLES},
    **{name: (Category.ANIMAL, "animal") for name in ANIMALS},
}


SAME_OBJECT_IOU = 0.7


def merge_duplicates(detections: list[Detection]) -> list[Detection]:
    """Un même véhicule est parfois rendu deux fois, « car » et « truck » : garder le plus sûr."""
    kept: list[Detection] = []
    for d in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if not any(d.category is k.category and d.box.iou(k.box) >= SAME_OBJECT_IOU for k in kept):
            kept.append(d)
    return kept


class Detector(Protocol):
    def detect(self, image: np.ndarray, min_confidence: float) -> list[Detection]: ...


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def openvino_model(model: Path) -> Path:
    """Version du modèle pour processeur Intel, préparée une seule fois à côté de l'original."""
    from ultralytics import YOLO

    ready = model.with_name(f"{model.stem}_openvino_model")
    description = ready / f"{model.stem}.xml"
    if not description.exists() or description.stat().st_mtime < model.stat().st_mtime:
        log.info("préparation de %s pour OpenVINO", model.name)
        sys.modules.setdefault("openvino_telemetry", None)  # aucune statistique d'usage envoyée
        YOLO(str(model)).export(format="openvino", dynamic=True, verbose=False)
    return ready


def check_openvino() -> None:
    """Essai dans un processus à part : dans certains conteneurs, OpenVINO plante sans erreur à attraper."""
    code = "import openvino; openvino.Core().available_devices"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=60)


class YoloDetector:
    """Un seul modèle partagé par toutes les caméras, protégé par un verrou."""

    def __init__(self, model: str, device: str = "auto", imgsz: int = 640):
        from ultralytics import YOLO
        from ultralytics.utils.events import events

        events.enabled = False  # aucune statistique d'usage envoyée
        Path(model).parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(model)
        self._device = engine = pick_device(device)
        self._imgsz = imgsz
        self._lock = threading.Lock()
        self._classes = [i for i, name in self._model.names.items() if name in LABELS]
        if not self._classes:
            raise ValueError(f"le modèle {model} ne connaît aucune classe utile")
        if self._device == "cpu" and find_spec("openvino"):
            try:
                check_openvino()
                fast = YOLO(str(openvino_model(Path(model))), task="detect")
                fast.predict(np.zeros((360, 640, 3), np.uint8), device="cpu", imgsz=imgsz, verbose=False)
                self._model, engine = fast, "openvino"
            except Exception as exc:  # plus lent sans lui, mais la surveillance continue
                log.warning("OpenVINO inutilisable (%s), PyTorch prend le relais", type(exc).__name__)
        log.info("modèle %s chargé sur %s", Path(model).name, engine)

    def detect(self, image: np.ndarray, min_confidence: float) -> list[Detection]:
        with self._lock:
            result = self._model.predict(
                image,
                device=self._device,
                imgsz=self._imgsz,
                conf=min_confidence,
                classes=self._classes,
                verbose=False,
            )[0]
            rows = result.boxes.data.tolist()
        detections = []
        for x1, y1, x2, y2, confidence, cls in rows:
            category, label = LABELS[result.names[int(cls)]]
            detections.append(Detection(category, label, confidence, Box(x1, y1, x2, y2)))
        return merge_duplicates(detections)

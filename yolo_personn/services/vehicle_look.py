"""Estime la couleur et le type d'un véhicule sur sa photo. De nuit, il ne répond pas."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from yolo_personn.models.domain import Box

log = logging.getLogger(__name__)
DARK = 110  # luminosité médiane de l'image : 138 le jour, moins de 100 la nuit
DOORS = (0.25, 0.45, 0.75, 0.70)  # carrosserie sans les vitres ni les roues
BLACK, WHITE = 95, 155
VIVID, VIVID_SHARE = 95, 0.3
HUES = ((10, "red"), (35, "yellow"), (85, "green"), (130, "blue"), (165, "purple"), (181, "red"))
URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx"
SHA256 = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
SIDE = 224
MARGIN = 0.04
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def is_dark(image: np.ndarray) -> bool:
    return float(np.median(cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY))) < DARK


class BestShot:
    """Garde la meilleure photo d'un véhicule : grande, nette et entière."""

    def __init__(self) -> None:
        self.image: np.ndarray | None = None
        self.label = "car"
        self.dark = False
        self._score = -1.0

    def add(self, image: np.ndarray, box: Box, confidence: float, label: str) -> None:
        self.label = label
        height, width = image.shape[:2]
        whole = box.x1 > 2 and box.y1 > 2 and box.x2 < width - 2 and box.y2 < height - 2
        score = box.area * confidence * (1.0 if whole else 0.4)
        if score <= self._score * 1.1:
            return
        dx, dy = (box.x2 - box.x1) * MARGIN, (box.y2 - box.y1) * MARGIN
        y1, y2 = max(0, int(box.y1 - dy)), min(height, int(box.y2 + dy))
        self.image = image[y1:y2, max(0, int(box.x1 - dx)) : min(width, int(box.x2 + dx))].copy()
        self._score, self.dark = score, is_dark(image)


def color_of(vehicle: np.ndarray) -> str:
    """Teinte des portes si elle est franche, sinon leur luminosité."""
    height, width = vehicle.shape[:2]
    x1, y1, x2, y2 = DOORS
    doors = vehicle[int(y1 * height) : int(y2 * height) + 1, int(x1 * width) : int(x2 * width) + 1]
    hue, saturation, value = cv2.cvtColor(doors, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int).T
    vivid = (saturation > VIVID) & (value > 60)
    if vivid.mean() > VIVID_SHARE:
        middle = np.median(hue[vivid])
        return next(name for limit, name in HUES if middle < limit)
    light = np.median(value)
    return "black" if light < BLACK else "gray" if light < WHITE else "white"


def _fetch(path: Path) -> None:
    """Modèle public, téléchargé une fois et vérifié ; aucune image n'est envoyée."""
    log.info("téléchargement du modèle %s", path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise OSError("modèle téléchargé inattendu")
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)


class BodyType:
    def __init__(self, model: str | Path):
        import onnxruntime

        path = Path(model)
        if not path.exists():
            _fetch(path)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        known = json.loads(Path(__file__).with_name("body_types.json").read_text(encoding="utf-8"))
        self._types, self._vectors = known["types"], np.array(known["vectors"], np.float32)
        self._lock = threading.Lock()

    def of(self, vehicle: np.ndarray) -> str:
        height, width = vehicle.shape[:2]
        side = max(height, width)
        square = np.full((side, side, 3), 114, np.uint8)
        top, left = (side - height) // 2, (side - width) // 2
        square[top : top + height, left : left + width] = vehicle
        small = cv2.resize(square, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        pixels = (cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
        batch = pixels.transpose(2, 0, 1)[None].astype(np.float32)
        with self._lock:
            vector = self._session.run(["image_embeds"], {"pixel_values": batch})[0][0]
        return self._types[int(np.argmax(self._vectors @ vector))]


class VehicleLook:
    def __init__(self, body: BodyType | None = None):
        self._body = body

    def describe(self, vehicle: np.ndarray, label: str, dark: bool) -> tuple[str | None, str | None]:
        """Type et couleur ; `label` vient du détecteur, sûr pour un vélo mais pas pour une camionnette."""
        if label not in ("car", "truck"):
            return label, None
        if dark or vehicle.size == 0:
            return None, None
        return (self._body.of(vehicle) if self._body else None), color_of(vehicle)


def make_look(model: str) -> VehicleLook:
    try:
        return VehicleLook(BodyType(model))
    except (ImportError, OSError) as exc:
        log.warning("type des véhicules indisponible (%s)", type(exc).__name__)
        return VehicleLook()

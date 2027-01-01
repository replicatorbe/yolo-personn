"""Résume une image découpée en une signature (CLIP), comparable à d'autres. Rien ne quitte l'ordinateur."""

from __future__ import annotations

import hashlib
import logging
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)
URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx"
SHA256 = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
SIDE = 224
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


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


class ImageEncoder:
    def __init__(self, model: str | Path):
        import onnxruntime

        path = Path(model)
        if not path.exists():
            _fetch(path)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self._session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def encode(self, image: np.ndarray) -> np.ndarray:
        """Vecteur de longueur 1."""
        height, width = image.shape[:2]
        side = max(height, width)
        square = np.full((side, side, 3), 114, np.uint8)
        top, left = (side - height) // 2, (side - width) // 2
        square[top : top + height, left : left + width] = image
        small = cv2.resize(square, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        pixels = (cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
        batch = pixels.transpose(2, 0, 1)[None].astype(np.float32)
        with self._lock:
            vector = self._session.run(["image_embeds"], {"pixel_values": batch})[0][0]
        return vector / np.linalg.norm(vector)


def make_encoder(model: str) -> ImageEncoder | None:
    try:
        return ImageEncoder(model)
    except (ImportError, OSError) as exc:
        log.warning("modèle d'image indisponible (%s)", type(exc).__name__)
        return None

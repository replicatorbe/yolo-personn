"""Sources d'images : flux réseau (dernière image disponible) ou fichier rejoué."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import Protocol

import av
import cv2
import numpy as np

log = logging.getLogger(__name__)
TIMEOUT_S = 10.0
PLANAR = ("yuv420p", "yuvj420p")  # la luminosité y est un plan à part
FULL_RANGE = 2  # sinon la luminosité va de 16 à 235


class Frame:
    """Image et son heure. Celle d'un flux n'est convertie en couleurs que si quelqu'un la demande."""

    __slots__ = ("_image", "_picture", "ts")

    def __init__(self, image: np.ndarray | None, ts: float, picture: av.VideoFrame | None = None):
        self._image = image
        self._picture = picture
        self.ts = ts  # secondes epoch

    @property
    def image(self) -> np.ndarray:
        if self._image is None:
            self._image, self._picture = self._picture.to_ndarray(format="bgr24"), None
        return self._image

    def luma(self, size: tuple[int, int]) -> np.ndarray:
        """Luminosité réduite, lue directement dans le flux : bien moins de calcul que les couleurs."""
        picture = self._picture
        if picture is None or picture.format.name not in PLANAR:
            small = cv2.resize(self.image, size, interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        plane = picture.planes[0]
        pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[:, : plane.width]
        small = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        full = picture.format.name == "yuvj420p" or picture.color_range == FULL_RANGE
        return small if full else cv2.convertScaleAbs(cv2.subtract(small, 16), alpha=255 / 219)


class VideoSource(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def frames(self, fps: float) -> Iterator[Frame | None]:
        """Produit les images à la cadence demandée ; None signale que le flux est coupé."""
        ...


class LiveSource:
    """Lit le flux en continu dans un thread et ne garde que la dernière image (aucun retard accumulé)."""

    def __init__(self, camera_id: str, url: str, reconnect_s: float = 5.0):
        self._id = camera_id  # seul élément journalisé : l'URL contient des identifiants
        self._url = url
        self._reconnect_s = reconnect_s
        self._latest: Frame | None = None
        self._online = False
        self._period = 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"video-{camera_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def _set_offline(self) -> None:
        with self._cond:
            self._online = False
            self._cond.notify_all()

    def _run(self) -> None:
        failed = False
        while not self._stop.is_set():
            try:
                # PyAV plutôt qu'OpenCV, qui n'ouvre qu'un flux à la fois : une caméra en panne
                # retarderait la reconnexion de toutes les autres
                options = {"rtsp_transport": "tcp"} if self._url.startswith("rtsp") else {}
                with av.open(self._url, options=options, timeout=(TIMEOUT_S, TIMEOUT_S)) as container:
                    log.info("%s : flux connecté", self._id)
                    failed = False
                    self._read(container)
                if not self._stop.is_set():
                    log.warning("%s : flux interrompu", self._id)
            except Exception as exc:  # même imprévue, une erreur ne doit pas arrêter la caméra pour de bon
                if not failed:  # une ligne par panne ; le texte de l'erreur contiendrait l'URL
                    log.warning("%s : flux indisponible (%s), nouvel essai", self._id, type(exc).__name__)
                failed = True
            self._set_offline()
            self._stop.wait(self._reconnect_s)

    def _read(self, container: av.container.InputContainer) -> None:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1  # flux légers : un thread par caméra suffit
        last = 0.0
        for picture in container.decode(stream):
            if self._stop.is_set():
                return
            # tout est décodé, mais seules les images utiles sont gardées
            now = time.monotonic()
            if now - last < self._period / 2:
                continue
            last = now
            with self._cond:
                self._latest = Frame(None, time.time(), picture)
                self._online = True
                self._cond.notify_all()

    def frames(self, fps: float) -> Iterator[Frame | None]:
        self._period = 1 / fps
        seen: Frame | None = None
        while not self._stop.is_set():
            started = time.monotonic()
            with self._cond:
                self._cond.wait_for(
                    lambda: self._stop.is_set() or (self._online and self._latest is not seen),  # noqa: B023
                    timeout=1.0,
                )
                frame, online = self._latest, self._online
            if self._stop.is_set():
                return
            if not online:
                yield None
            elif frame is not None and frame is not seen:
                seen = frame
                yield frame
            self._stop.wait(max(0.0, self._period - (time.monotonic() - started)))


class FileSource:
    """Rejoue une vidéo aussi vite que possible, avec l'heure reconstruite d'après la position."""

    def __init__(self, path: str, start_ts: float | None = None):
        self._path = path
        self._start_ts = time.time() if start_ts is None else start_ts
        self._stopped = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stopped = True

    def frames(self, fps: float) -> Iterator[Frame | None]:
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            raise FileNotFoundError(f"vidéo illisible : {self._path}")
        native = cap.get(cv2.CAP_PROP_FPS) or 25.0
        index, due = 0, 0.0
        try:
            while not self._stopped and cap.grab():
                position = index / native
                index += 1
                if position + 1e-6 < due:
                    continue
                due += 1 / fps
                ok, image = cap.retrieve()
                if ok:
                    yield Frame(image, self._start_ts + position)
        finally:
            cap.release()

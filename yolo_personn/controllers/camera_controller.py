"""Boucle d'une caméra : image → mouvement → détection → suivi → présence → messages."""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from yolo_personn.config import CameraConfig
from yolo_personn.models.domain import Detection
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.plates import Passage
from yolo_personn.models.repository import PlateRepository, identify
from yolo_personn.services.detector import Detector
from yolo_personn.services.motion import MotionDetector
from yolo_personn.services.mqtt import Transport
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.presence import PresenceEngine
from yolo_personn.services.tracker import Tracker
from yolo_personn.services.video import Frame, VideoSource
from yolo_personn.views.mqtt_messages import MqttView

log = logging.getLogger(__name__)
HEARTBEAT_S = 1.0  # même sans mouvement, une personne immobile doit rester détectée


class CameraController:
    def __init__(
        self,
        config: CameraConfig,
        source: VideoSource,
        detector: Detector,
        transport: Transport,
        view: MqttView,
        plates: PlateCollector | None = None,
        repository: PlateRepository | None = None,
        record: bool = True,
    ):
        self._config = config
        self._source = source
        self._detector = detector
        self._transport = transport
        self._view = view
        self._plates = plates
        self._repository = repository
        self._record = record
        self._zones = ZoneFilter(config.zones.include, config.zones.exclude)
        self._motion = MotionDetector()
        self._tracker = Tracker(config.min_hits, config.rest_after_s)
        self._presence = PresenceEngine(config.id, config.clear_s)
        self._last_analysis = float("-inf")
        self._online: bool | None = None
        self._thread = threading.Thread(target=self.run, name=f"camera-{config.id}", daemon=True)
        self.frames = 0
        self.analysed = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._source.stop()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def run(self) -> None:
        self._set_online(False)
        for category in self._config.confidence:
            self._transport.send(self._view.state(self._config.id, category, False))
        self._source.start()
        for frame in self._source.frames(self._config.fps):
            try:
                self._step(frame)
            except Exception:  # une image défectueuse ne doit pas arrêter la surveillance
                log.exception("%s : image ignorée", self._config.id)
        if self._plates is not None:
            self._publish_plates(self._plates.close())
        self._publish(self._presence.close())

    def _step(self, frame: Frame | None) -> None:
        self._set_online(frame is not None)
        if frame is None:
            self._publish(self._presence.update([], time.time()))
        else:
            self.process(frame)

    def process(self, frame: Frame) -> None:
        self.frames += 1
        motion = self._motion.update(frame.image)
        if motion.scene_changed:
            self._tracker.reset_scene()
        due = frame.ts - self._last_analysis >= HEARTBEAT_S
        if not (motion.moving or due or self._tracker.pending):
            return
        self._last_analysis = frame.ts
        self.analysed += 1
        image = self._undistort(frame.image)
        tracks = self._tracker.update(self._detect(image), frame.ts)
        self._publish(self._presence.update(tracks, frame.ts))
        if self._plates is not None:
            self._publish_plates(self._plates.update(image, tracks, frame.ts))

    def _undistort(self, image: np.ndarray) -> np.ndarray:
        """Rend à l'image son ratio réel : les flux secondaires sont souvent écrasés en largeur."""
        ratio = self._config.aspect_ratio
        height, width = image.shape[:2]
        if ratio is None or abs(width / height - ratio) < 0.02:
            return image
        return cv2.resize(image, (width, round(width / ratio)), interpolation=cv2.INTER_AREA)

    def _detect(self, image: np.ndarray) -> list[Detection]:
        height, width = image.shape[:2]
        thresholds = self._config.confidence
        return [
            d
            for d in self._detector.detect(image, min(thresholds.values()))
            if d.category in thresholds
            and d.confidence >= thresholds[d.category]
            and self._zones.accepts((d.box.foot[0] / width, d.box.foot[1] / height))
        ]

    def _set_online(self, online: bool) -> None:
        if online != self._online:
            self._online = online
            self._transport.send(self._view.camera_status(self._config.id, online))

    def _publish_plates(self, passages: list[Passage]) -> None:
        for passage in passages:
            vehicle = None
            if self._repository is not None:
                vehicle = identify(passage.plate, self._repository.vehicles())
                if self._record:
                    self._repository.add_passage(passage)
            # la plaque elle-même n'est jamais journalisée
            log.info("%s : plaque lue (%s)", self._config.id, "connue" if vehicle else "inconnue")
            self._transport.send(self._view.plate(passage, self._config.name, vehicle))

    def _publish(self, events) -> None:
        for event in events:
            log.info(
                "%s : %s %s (%s, %.2f)",
                self._config.id,
                event.category,
                "terminé" if event.ended_at is not None else "détecté",
                event.label,
                event.confidence,
            )
            for message in self._view.event(event, self._config.name):
                self._transport.send(message)

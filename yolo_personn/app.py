"""Assemblage et cycle de vie de l'application."""

from __future__ import annotations

import logging
import threading
import time

from yolo_personn.config import Config
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category
from yolo_personn.services.detector import Detector, YoloDetector
from yolo_personn.services.mqtt import ConsoleTransport, MqttTransport, Transport
from yolo_personn.services.video import LiveSource
from yolo_personn.views.mqtt_messages import MqttView

log = logging.getLogger(__name__)
REPORT_S = 60


def make_view(config: Config) -> MqttView:
    return MqttView(config.mqtt.base_topic, config.mqtt.discovery.prefix)


class App:
    def __init__(self, config: Config, dry_run: bool = False, detector: Detector | None = None):
        view = make_view(config)
        self._transport: Transport = (
            ConsoleTransport()
            if dry_run
            else MqttTransport(config.mqtt, view.app_status(True), view.app_status(False))
        )
        detector = detector or YoloDetector(
            config.detector.model, config.detector.device, config.detector.imgsz
        )
        self._controllers = {
            c.id: CameraController(c, LiveSource(c.id, c.url), detector, self._transport, view)
            for c in config.cameras
            if c.enabled
        }
        self._discovery = [
            view.discovery(
                c.id,
                c.name,
                category,
                config.mqtt.discovery.enabled and c.enabled and category in c.confidence,
            )
            for c in config.cameras
            for category in Category
        ]
        self._dry_run = dry_run

    def run(self, stop: threading.Event) -> None:
        if not self._dry_run:
            for message in self._discovery:
                self._transport.send(message)
        self._transport.start()
        for controller in self._controllers.values():
            controller.start()
        log.info("%d caméra(s) surveillée(s)", len(self._controllers))
        try:
            self._report_until(stop)
        finally:
            for controller in self._controllers.values():
                controller.stop()
            self._transport.stop()
            log.info("arrêté")

    def _report_until(self, stop: threading.Event) -> None:
        previous = {cid: (0, 0) for cid in self._controllers}
        started = time.monotonic()
        while not stop.wait(REPORT_S):
            elapsed, started = time.monotonic() - started, time.monotonic()
            parts = []
            for cid, controller in self._controllers.items():
                current = (controller.frames, controller.analysed)
                seen, analysed = (c - p for c, p in zip(current, previous[cid], strict=True))
                previous[cid] = current
                parts.append(f"{cid} {seen / elapsed:.1f}/{analysed / elapsed:.1f}")
            log.info("images reçues/analysées par seconde : %s", ", ".join(parts))

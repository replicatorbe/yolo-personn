"""Assemblage et cycle de vie de l'application."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from datetime import datetime

from yolo_personn.config import CameraConfig, Config, ConfigError
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.controllers.web_controller import create_app
from yolo_personn.models.alerts import AlertBook
from yolo_personn.models.domain import Category
from yolo_personn.models.parking import ParkedPlates, VehicleSightings
from yolo_personn.models.repository import Repository
from yolo_personn.services.animal_check import ModelCheck
from yolo_personn.services.detector import Detector, YoloDetector
from yolo_personn.services.house_reporter import HouseReporter
from yolo_personn.services.image_encoder import make_encoder
from yolo_personn.services.mqtt import ConsoleTransport, MqttTransport, Transport
from yolo_personn.services.pet_check import make_pet_check
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.plate_area import PlateAreaCollector
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.plate_worker import PlateWorker
from yolo_personn.services.vehicle_look import BodyType, VehicleLook
from yolo_personn.services.video import LiveSource
from yolo_personn.services.web_server import WebServer
from yolo_personn.views.home_assistant import house_discovery
from yolo_personn.views.mqtt_messages import MqttView

log = logging.getLogger(__name__)
REPORT_S = 60


def make_view(config: Config) -> MqttView:
    return MqttView(config.mqtt.base_topic, config.mqtt.discovery.prefix)


def make_collectors(
    config: Config, cameras: list[CameraConfig], parked: ParkedPlates | None = None
) -> dict[str, PlateWorker | PlateAreaCollector]:
    """Un collecteur par caméra « plates » ; le lecteur, lourd, n'est chargé que s'il sert."""
    cameras = [c for c in cameras if c.plates]
    if not cameras:
        return {}
    try:
        from yolo_personn.services.plate_reader import AlprReader

        reader = AlprReader(config.plates.detector_model, config.plates.ocr_model)
    except ImportError:
        raise ConfigError("lecture des plaques non installée : uv sync --extra plates") from None
    p = config.plates
    return {
        c.id: PlateAreaCollector(c.id, reader, p.min_width, p.formats, c.plate_area, parked)
        if c.plate_area
        else PlateWorker(PlateCollector(c.id, reader, p.min_width, p.formats, parked))
        for c in cameras
    }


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
        cameras = [c for c in config.cameras if c.enabled]
        collectors = make_collectors(config, cameras, parked := ParkedPlates())
        self._repository = Repository(config.storage.database)
        self._store = PhotoStore(config.storage.photos)
        self._config = config
        alerts = AlertBook(a.rule() for a in config.alerts)  # partagé : le délai vaut pour toutes les caméras
        check = None
        if any(a.confirm for a in config.alerts) or any(
            c.check_people
            or c.confirm_people
            or (c.check_animals and c.photos)
            or any(s.check_car for s in c.spots)
            for c in cameras
        ):
            check = ModelCheck(
                YoloDetector(config.detector.check_model, config.detector.device, config.detector.imgsz)
            )
        self._follows_traffic = any(c.traffic for c in cameras)
        gate_vehicle = next((c.id for c in cameras if c.gate_vehicle), "")
        looks, knows_pet = self._follows_traffic or gate_vehicle, any(c.check_pet for c in cameras)
        encoder = make_encoder(config.detector.look_model) if looks or knows_pet else None
        look = VehicleLook(BodyType(encoder) if encoder else None) if looks else None
        pet_check = make_pet_check(encoder, config.detector.pet_model) if knows_pet else None
        sightings = VehicleSightings()
        self._house = HouseReporter(self._transport, view, [c.id for c in cameras])
        self._controllers = {
            c.id: CameraController(
                c,
                LiveSource(c.id, c.url),
                detector,
                self._transport,
                view,
                self._repository,
                collectors.get(c.id),
                self._store,
                record=not dry_run,
                alerts=alerts,
                parked=parked,
                sightings=sightings,
                animal_check=check,
                house=self._house,
                look=look,
                pet_check=pet_check,
                alert_photo=config.mqtt.alert_photo,
            )
            for c in cameras
        }
        web = config.web
        self._web = (
            WebServer(create_app(web, self._controllers, self._repository, self._store), web.host, web.port)
            if web.enabled
            else None
        )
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
        self._discovery += [
            view.plate_discovery(c.id, c.name, config.mqtt.discovery.enabled and c.enabled and c.plates)
            for c in config.cameras
        ]
        self._discovery += [
            # une place dont la plaque est connue devient une voiture de la maison
            view.spot_discovery(
                c.id, c.name, s.id, s.name, config.mqtt.discovery.enabled and c.enabled and not s.plate
            )
            for c in config.cameras
            for s in c.spots
        ]
        self._discovery.append(view.alert_discovery(config.mqtt.discovery.enabled and bool(config.alerts)))
        self._discovery += house_discovery(
            view,
            [(c.id, s.id, s.name) for c in cameras for s in c.spots if s.plate],
            config.mqtt.discovery.enabled,
            gate=any(c.gate_zone for c in cameras),
            street=any(c.gate_zone or c.property_zone for c in cameras),
            spots=any(c.spots for c in cameras),
            objects=[(c.id, o.id, o.name) for c in cameras for o in c.objects],
            traffic=self._follows_traffic,
            gate_vehicle=gate_vehicle,
            entrance=any(c.entrance for c in cameras),
            gate_photo=config.mqtt.alert_photo,
            photo=config.mqtt.alert_photo and bool(config.alerts),
        )
        self._dry_run = dry_run

    def run(self, stop: threading.Event) -> None:
        if not self._dry_run:
            for message in self._discovery:
                self._transport.send(message)
        self._tidy()
        self._transport.start()
        for controller in self._controllers.values():
            controller.start()
        if self._web is not None:
            self._web.start()
        log.info("%d caméra(s) surveillée(s)", len(self._controllers))
        try:
            self._report_until(stop)
        finally:
            if self._web is not None:
                self._web.stop()
            for controller in self._controllers.values():
                controller.stop()
            self._house.close(time.time())
            self._transport.stop()
            self._repository.close()
            log.info("arrêté")

    def _tidy(self) -> None:
        for task in (self._purge, self._count_traffic):
            try:
                task()
            except (OSError, sqlite3.Error) as exc:  # disque plein, base bloquée : la surveillance continue
                log.error("entretien impossible (%s)", type(exc).__name__)

    def _purge(self) -> None:
        if self._dry_run:
            return
        now, count = time.time(), 0
        if days := self._config.plates.retention_days:
            count += self._repository.purge_passages(now - days * 86400)
        if days := self._config.storage.retention_days:
            before = now - days * 86400
            # fichiers d'abord : une interruption ne doit pas laisser une photo sans fiche
            self._store.purge(self._repository.expired_photos(before), before)
            count += self._repository.purge_history(before)
        if count:
            log.info("%d enregistrement(s) effacé(s) : durée de conservation atteinte", count)

    def _count_traffic(self) -> None:
        """Remet aussi les compteurs à zéro à minuit."""
        if self._follows_traffic:
            day = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            self._house.traffic_today(day.date().isoformat(), self._repository.count_traffic(day.timestamp()))

    def _report_until(self, stop: threading.Event) -> None:
        previous = {cid: (0, 0) for cid in self._controllers}
        started = time.monotonic()
        while not stop.wait(REPORT_S):
            self._tidy()
            elapsed, started = time.monotonic() - started, time.monotonic()
            parts = []
            for cid, controller in self._controllers.items():
                current = (controller.frames, controller.analysed)
                seen, analysed = (c - p for c, p in zip(current, previous[cid], strict=True))
                previous[cid] = current
                parts.append(f"{cid} {seen / elapsed:.1f}/{analysed / elapsed:.1f}")
            log.info("images reçues/analysées par seconde : %s", ", ".join(parts))

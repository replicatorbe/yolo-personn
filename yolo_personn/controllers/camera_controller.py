"""Boucle d'une caméra : image → mouvement → détection → suivi → présence → messages."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace

import cv2
import numpy as np

from yolo_personn.config import CameraConfig
from yolo_personn.models.alerts import AlertBook
from yolo_personn.models.domain import Category, Detection, PresenceEvent, Sighting
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.parking import ParkedPlates, SpotChange, SpotState
from yolo_personn.models.plates import Passage
from yolo_personn.models.repository import Repository, identify
from yolo_personn.services.animal_check import AnimalCheck
from yolo_personn.services.detector import Detector
from yolo_personn.services.motion import MotionDetector
from yolo_personn.services.mqtt import Transport
from yolo_personn.services.parking import SpotWatcher
from yolo_personn.services.photo_session import PhotoCollector
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.plate_area import PlateAreaCollector
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.presence import PresenceEngine
from yolo_personn.services.tracker import Track, Tracker
from yolo_personn.services.video import Frame, VideoSource
from yolo_personn.views.mqtt_messages import MqttView
from yolo_personn.views.renderer import render

log = logging.getLogger(__name__)
HEARTBEAT_S = 1.0  # même sans mouvement, une personne immobile doit rester détectée
VISITOR_S = 300.0  # entre la plaque lue à l'entrée et la voiture garée
VISITOR = "Autre véhicule"


class CameraController:
    def __init__(
        self,
        config: CameraConfig,
        source: VideoSource,
        detector: Detector,
        transport: Transport,
        view: MqttView,
        repository: Repository,
        plates: PlateCollector | PlateAreaCollector | None = None,
        store: PhotoStore | None = None,
        record: bool = True,
        alerts: AlertBook | None = None,
        parked: ParkedPlates | None = None,
        animal_check: AnimalCheck | None = None,
    ):
        """`record` : False pour un essai, rien n'est alors enregistré."""
        self.config = self._config = config
        self._source = source
        self._detector = detector
        self._transport = transport
        self._view = view
        self._repository = repository
        self._plates = plates
        self._store = store
        self._photos = PhotoCollector(config.id, config.photos) if store and config.photos else None
        self._record = record
        # une zone tracée dans l'interface remplace celle du fichier de configuration
        self.zones = repository.zones(config.id) or ZoneFilter(config.zones.include, config.zones.exclude)
        self._last: tuple[np.ndarray, list[Detection]] | None = None
        self.present: dict[Category, PresenceEvent] = {}
        self._motion = MotionDetector()
        self._spots = [SpotWatcher(s) for s in config.spots]
        self._spot_plates = {s.id: s.plate for s in config.spots}
        self._parked = parked or ParkedPlates()
        for plate in self._spot_plates.values():
            self._parked.expect(plate)
        self._last_plate: Passage | None = None
        self._animal_check = animal_check if config.check_animals else None
        self._alert_zone = ZoneFilter(config.alert_zone, [])
        self._alertable: dict[Category, str] = {}  # présences entrées dans la zone d'alerte
        self._alerts = alerts or AlertBook([])
        self._tracker = Tracker(config.min_hits, config.rest_after_s, config.steady_glare)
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
        if self._photos is not None:
            self._save_photos(self._photos.close())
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
            if self._plates is not None:
                self._plates.reset_scene()
        due = frame.ts - self._last_analysis >= HEARTBEAT_S
        if not (motion.moving or due or self._tracker.pending):
            return
        self._last_analysis = frame.ts
        self.analysed += 1
        image = self._undistort(frame.image)
        detections = self._detect(image)
        self._last = (image, detections)
        tracks = self._tracker.update(detections, frame.ts)
        self._publish(self._presence.update(tracks, frame.ts))
        self._alert(image, tracks, frame.ts)
        self._watch_spots(image, frame.ts)
        photos = []
        if self._photos is not None:
            photos = self._photos.update(image, tracks, frame.ts, self._tracker.animals(frame.ts))
        if self._plates is not None:
            self._publish_plates(self._plates.update(image, tracks, frame.ts))
            if self._photos is not None:
                for track_id in self._plates.parked_tracks:
                    self._photos.hide(track_id)
        self._save_photos(photos)

    @property
    def online(self) -> bool:
        return bool(self._online)

    def snapshot(self) -> bytes | None:
        """Dernière image analysée, avec les objets détectés."""
        return render(*self._last) if self._last is not None else None

    def _undistort(self, image: np.ndarray) -> np.ndarray:
        """Rend à l'image son ratio réel : les flux secondaires sont souvent écrasés en largeur."""
        ratio = self._config.aspect_ratio
        height, width = image.shape[:2]
        if ratio is None or abs(width / height - ratio) < 0.02:
            return image
        return cv2.resize(image, (width, round(width / ratio)), interpolation=cv2.INTER_AREA)

    def _detect(self, image: np.ndarray) -> list[Detection]:
        height, width = image.shape[:2]
        thresholds, zones = self._config.confidence, self.zones
        return [
            d
            for d in self._detector.detect(image, min(thresholds.values()))
            if d.category in thresholds
            and d.confidence >= thresholds[d.category]
            and zones.accepts((d.box.foot[0] / width, d.box.foot[1] / height))
        ]

    def _set_online(self, online: bool) -> None:
        if online != self._online:
            self._online = online
            self._transport.send(self._view.camera_status(self._config.id, online))

    def _publish_plates(self, passages: list[Passage]) -> None:
        for passage in passages:
            vehicle = identify(passage.plate, self._repository.vehicles())
            self._last_plate = passage
            if self._record:
                self._repository.add_passage(passage)
                self._save_plate_photo(passage)
                if self._photos is not None:
                    self._photos.attach(passage.track_id, passage.id)
            # la plaque elle-même n'est jamais journalisée
            log.info("%s : plaque lue (%s)", self._config.id, "connue" if vehicle else "inconnue")
            self._transport.send(self._view.plate(passage, self._config.name, vehicle))

    def _save_plate_photo(self, passage: Passage) -> None:
        image = self._plates.photo(passage)
        if image is None:
            return
        at = passage.seen_at
        sighting = Sighting(
            self._config.id, Category.VEHICLE, "car", passage.confidence, at, at, passage_id=passage.id
        )
        self._save_photos([(sighting, image)])

    def _watch_spots(self, image: np.ndarray, ts: float) -> None:
        for watcher in self._spots:
            before = watcher.state
            state = watcher.update(image, ts)
            if state is not None:
                if state.occupied:
                    state = watcher.state = replace(state, visitor=self._visitor(state))
                else:
                    self._last_plate = None  # sa plaque, relue en partant, n'annonce pas la voiture suivante
                usual = state.occupied and state.visitor is None
                self._parked.set(self._spot_plates[state.spot_id], usual)
                log.info(
                    "%s : place %s %s (grain %.3f)",
                    self._config.id,
                    state.spot_id,
                    "occupée" if state.occupied else "vide",
                    watcher.grain,
                )
                if self._record and state.since is not None:
                    visitor = state.visitor if state.occupied else before and before.visitor
                    change = SpotChange(self._config.id, visitor or state.name, state.occupied, state.since)
                    self._repository.add_spot_change(change)
                self._transport.send(self._view.spot(self._config.id, self._config.name, state))

    def _visitor(self, state: SpotState) -> str | None:
        last, usual = self._last_plate, self._spot_plates[state.spot_id]
        if not usual or last is None or state.since is None or state.since - last.seen_at > VISITOR_S:
            return None
        if self._parked.usual(last.plate):
            return None
        vehicle = identify(last.plate, self._repository.vehicles())
        return vehicle.name if vehicle else VISITOR

    def _alert(self, image: np.ndarray, tracks: list[Track], ts: float) -> None:
        height, width = image.shape[:2]
        for track in tracks:
            x, y = track.box.foot
            event = self.present.get(track.category)
            if event is not None and self._alert_zone.accepts((x / width, y / height)):
                self._alertable[track.category] = event.id
        present = [e for e in self.present.values() if self._alertable.get(e.category) == e.id]
        for alert in self._alerts.check(present, ts):
            log.info("%s : alerte %s", self._config.id, alert.rule.id)
            self._transport.send(self._view.alert(alert, self._config.name))

    @property
    def spots(self) -> list[SpotState]:
        return [w.state for w in self._spots if w.state is not None]

    def _save_photos(self, photos: list[tuple[Sighting, np.ndarray]]) -> None:
        if not self._record:
            return
        for sighting, image in photos:
            if self._animal_check is not None and sighting.category is Category.PERSON:
                animal = self._animal_check.label(image)
                if animal is not None:
                    sighting.category, sighting.label = Category.ANIMAL, animal
            sighting.photo = self._store.save(sighting, image)
            self._repository.add_sighting(sighting)

    def _publish(self, events) -> None:
        for event in events:
            if event.ended_at is None:
                self.present[event.category] = event
            else:
                self.present.pop(event.category, None)
                if self._record:
                    self._repository.add_event(event)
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

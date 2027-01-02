"""Boucle d'une caméra : image → mouvement → détection → suivi → présence → messages."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable
from datetime import datetime

import cv2
import numpy as np

from yolo_personn.config import CameraConfig
from yolo_personn.models.alerts import AlertBook
from yolo_personn.models.domain import Box, Category, Detection, PresenceEvent, Sighting
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.house import GateWatch, Place, PlaceFinder, closest
from yolo_personn.models.parking import ParkedPlates, SpotState, VehicleSightings
from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.repository import Repository, identify
from yolo_personn.services.animal_check import AnimalCheck, PersonConfirm, PersonFilter
from yolo_personn.services.car_check import CarCheck
from yolo_personn.services.detector import Detector
from yolo_personn.services.entrance import EntranceWatch
from yolo_personn.services.gate_vehicle import GateVehicleWatch
from yolo_personn.services.house_reporter import HouseReporter
from yolo_personn.services.motion import SIZE, MotionDetector
from yolo_personn.services.mqtt import Transport
from yolo_personn.services.object_watch import ObjectWatcher
from yolo_personn.services.pet_check import PetCheck
from yolo_personn.services.photo_session import PhotoCollector
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.plate_area import PlateAreaCollector
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.plate_worker import PlateWorker
from yolo_personn.services.presence import PresenceEngine
from yolo_personn.services.spot_keeper import SpotKeeper
from yolo_personn.services.tracker import Track, Tracker
from yolo_personn.services.traffic_watch import TrafficWatch
from yolo_personn.services.vehicle_look import VehicleLook
from yolo_personn.services.video import Frame, VideoSource
from yolo_personn.views.mqtt_messages import MqttView
from yolo_personn.views.renderer import render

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
        repository: Repository,
        plates: PlateCollector | PlateWorker | PlateAreaCollector | None = None,
        store: PhotoStore | None = None,
        record: bool = True,
        alerts: AlertBook | None = None,
        parked: ParkedPlates | None = None,
        animal_check: AnimalCheck | None = None,
        house: HouseReporter | None = None,
        alert_photo: bool = False,
        look: VehicleLook | None = None,
        sightings: VehicleSightings | None = None,
        pet_check: PetCheck | None = None,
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
        self._parked = parked or ParkedPlates()
        self._sightings = sightings or VehicleSightings()
        self._spots = SpotKeeper(
            config.id,
            config.spots,
            self._parked,
            repository,
            record,
            self._sightings,
            CarCheck(animal_check) if animal_check else None,
        )
        self._objects = [ObjectWatcher(config.id, o, repository, record) for o in config.objects]
        self._traffic = (
            TrafficWatch(config.id, config.traffic.approaching, look or VehicleLook())
            if config.traffic
            else None
        )
        stop = config.gate_vehicle
        self._gate_vehicle = (
            GateVehicleWatch(config.id, stop.zone, stop.wait_s, look or VehicleLook()) if stop else None
        )
        self._entrance = EntranceWatch(config.entrance.zone) if config.entrance else None
        self._animal_check = animal_check if config.check_animals else None
        asked = config.check_people or config.confirm_people
        self._people = (
            PersonFilter(
                animal_check,
                config.confirm_people,
                config.confirm_score,
                pet_check if config.check_pet else None,
            )
            if animal_check and asked
            else None
        )
        self._confirm = PersonConfirm(animal_check) if animal_check else None
        self._places = PlaceFinder(config.property_zone, config.gate_zone)
        self._gate = GateWatch(config.gate_wait_s)
        self._house = house or HouseReporter(transport, view, [config.id])
        self._alert_photo = alert_photo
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
        self._tell_gate_vehicle()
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
            now = time.time()
            if self.frames:  # caméra perdue : une voiture a pu passer sans être vue
                self._sightings.saw(self._config.id, now)
            self._publish(self._presence.update([], now))
            self._house.people(self._config.id, [], now, self._config.clear_s)
        else:
            self.process(frame)

    def process(self, frame: Frame) -> None:
        self.frames += 1
        motion = self._motion.update(frame.luma(SIZE))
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
        if self._people is not None:
            tracks = self._people.keep(image, tracks, frame.ts)
        events = self._presence.update(tracks, frame.ts)
        self._locate(image, tracks, frame.ts)
        self._publish(events)
        self._alert(image, tracks, frame.ts)
        self._watch_spots(image, frame.ts)
        self._watch_traffic(image, tracks, frame.ts)
        self._watch_entrance(image, tracks, frame.ts)
        if self._gate_vehicle is not None and self._gate_vehicle.update(
            image, detections, frame.ts, lambda box: self._place(image, box) is not Place.STREET
        ):
            self._tell_gate_vehicle()
        photos = []
        if self._photos is not None:
            photos = self._photos.update(image, tracks, frame.ts, self._tracker.animals(frame.ts))
        if self._plates is not None:
            self._publish_plates(self._plates.update(image, tracks, frame.ts), tracks)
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
            and not (d.category is Category.PERSON and self._is_decor(d.box, width, height))
        ]

    def _is_decor(self, box: Box, width: int, height: int) -> bool:
        """Une vraie personne au même endroit dépasse du cadre de la statue."""
        return any(
            box.x1 >= x1 * width and box.y1 >= y1 * height and box.x2 <= x2 * width and box.y2 <= y2 * height
            for x1, y1, x2, y2 in self._config.decor
        )

    def _set_online(self, online: bool) -> None:
        if online != self._online:
            self._online = online
            self._transport.send(self._view.camera_status(self._config.id, online))
            self._house.set_online(self._config.id, online, time.time())

    def _publish_plates(self, passages: list[Passage], tracks: Iterable[Track] = ()) -> None:
        for passage in passages:
            vehicle = identify(passage.plate, self._repository.vehicles())
            self._spots.passage(passage)
            self._read_at_gate(passage, vehicle, tracks)
            if self._record:
                self._repository.add_passage(passage)
                self._save_plate_photo(passage)
                if self._photos is not None:
                    self._photos.attach(passage.track_id, passage.id)
            # la plaque elle-même n'est jamais journalisée
            log.info("%s : plaque lue (%s)", self._config.id, "connue" if vehicle else "inconnue")
            self._transport.send(self._view.plate(passage, self._config.name, vehicle))

    def _read_at_gate(self, passage: Passage, vehicle: Vehicle | None, tracks: Iterable[Track]) -> None:
        box = next((t.box for t in tracks if t.id == passage.track_id), None)
        if self._gate_vehicle is None or box is None:
            return
        name = vehicle.name if vehicle else None
        if self._gate_vehicle.read(passage.plate, name, self._parked.usual(passage.plate), box):
            self._tell_gate_vehicle(photo=False)

    def _tell_gate_vehicle(self, photo: bool = True) -> None:
        if self._gate_vehicle is None:
            return
        found = self._gate_vehicle.vehicle
        log.info("%s : véhicule au portail : %s", self._config.id, "oui" if found else "non")
        image = self._gate_vehicle.photo if found and photo and self._alert_photo else None
        self._house.gate_vehicle(found, None if image is None else cv2.imencode(".jpg", image)[1].tobytes())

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
        changed = self._spots.update(image, ts)
        if self._spots.unidentified and isinstance(self._plates, PlateAreaCollector):
            plate = self._plates.look(image, ts)
            if plate is not None:
                changed += self._spots.read_on_spot(plate)
        for state in changed:
            self._transport.send(self._view.spot(self._config.id, self._config.name, state))
            self._house.car(state)
        for watcher in self._objects:
            found = watcher.update(image, ts)
            if found is not None:
                self._house.object(found)
        for movement in self._spots.take_movements():
            self._house.movement(movement)

    def _locate(self, image: np.ndarray, tracks: list[Track], ts: float) -> None:
        """Retient pour chaque présence le lieu le plus proche de la maison, et informe la maison."""
        gate, seen = [], set()
        for track in tracks:
            place = self._place(image, track.box)
            event = self._presence.open[track.category]
            nearest = closest((event.place, place))
            if nearest is not event.place:
                event.place = nearest
                if track.category in self.present:
                    self._transport.send(self._view.attributes(event, self._config.name))
            if track.category is Category.VEHICLE and place is not Place.STREET:
                self._sightings.saw(self._config.id, ts)
            if track.category is Category.PERSON:
                seen.add(place)
                if place is Place.GATE:
                    gate.append(track.id)
        self._house.people(self._config.id, seen, ts, self._config.clear_s)
        if self._gate.update(gate, ts):
            log.info("%s : quelqu'un attend au portail", self._config.id)
            self._house.waiting(self._config.id, self._config.name, ts)

    def _place(self, image: np.ndarray, box: Box) -> Place:
        height, width = image.shape[:2]
        x, y = box.foot
        return self._places.at((x / width, y / height))

    def _watch_traffic(self, image: np.ndarray, tracks: list[Track], ts: float) -> None:
        if self._traffic is None:
            return
        for found in self._traffic.update(
            image, tracks, ts, lambda box: self._place(image, box) is Place.STREET
        ):
            log.info("%s : véhicule dans la rue (%s)", self._config.id, found.direction)
            if self._record:
                self._repository.add_street_pass(found)
            self._house.street_pass(found)
            day = datetime.fromtimestamp(ts).replace(hour=0, minute=0, second=0, microsecond=0)
            self._house.traffic_today(day.date().isoformat(), self._repository.count_traffic(day.timestamp()))

    def _watch_entrance(self, image: np.ndarray, tracks: list[Track], ts: float) -> None:
        if self._entrance is None:
            return
        entering = self._entrance.update(image, tracks, ts)
        if entering is not None:
            log.info("%s : une voiture %s", self._config.id, "entre" if entering else "sort")
            self._house.entrance(self._config.id, entering, ts)

    def _alert(self, image: np.ndarray, tracks: list[Track], ts: float) -> None:
        present = [e for e in self.present.values() if e.place is Place.PROPERTY]

        def sure(event: PresenceEvent) -> bool:
            if self._confirm is None or event.category is not Category.PERSON:
                return True
            people = [
                t.box
                for t in tracks
                if t.category is Category.PERSON and self._place(image, t.box) is Place.PROPERTY
            ]
            return self._confirm.sure(image, people, ts)

        for alert in self._alerts.check(present, ts, sure):
            log.info("%s : alerte %s", self._config.id, alert.rule.id)
            photo = self.snapshot() if self._alert_photo else None
            if photo is not None:  # avant l'alerte : une notification peut alors la montrer
                self._transport.send(self._view.alert_photo(photo))
            self._transport.send(self._view.alert(alert, self._config.name, photo is not None))

    @property
    def spots(self) -> list[SpotState]:
        return self._spots.states

    def _save_photos(self, photos: list[tuple[Sighting, np.ndarray]]) -> None:
        if not self._record:
            return
        for sighting, image in photos:
            if self._animal_check is not None and sighting.category is Category.PERSON:
                animal = self._animal_check.label(image)
                if animal is not None:
                    sighting.category, sighting.label = Category.ANIMAL, animal
            try:
                sighting.photo = self._store.save(sighting, image)
            except OSError as exc:  # disque plein
                log.error("%s : photo non enregistrée (%s)", self._config.id, type(exc).__name__)
                continue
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

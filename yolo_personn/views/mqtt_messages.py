"""Mise en forme des messages MQTT. Contrat décrit dans docs/mqtt.md."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from yolo_personn.models.alerts import Alert
from yolo_personn.models.domain import Category, PresenceEvent
from yolo_personn.models.gate_stay import GateVehicle
from yolo_personn.models.house import HouseState, Place
from yolo_personn.models.parking import Movement, SpotState
from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.traffic import StreetPass
from yolo_personn.views.labels import vehicle_fr

SCHEMA = 1
ONLINE, OFFLINE = "online", "offline"
NAMES = {Category.PERSON: "Personne", Category.ANIMAL: "Animal", Category.VEHICLE: "Véhicule"}
ANY_CAR = "{{ 'ON' if value_json.occupied else 'OFF' }}"
ICONS = {Category.PERSON: "mdi:account", Category.ANIMAL: "mdi:paw", Category.VEHICLE: "mdi:car"}


@dataclass(frozen=True, slots=True)
class Message:
    topic: str
    payload: str | bytes
    retain: bool


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


class MqttView:
    def __init__(self, base_topic: str, discovery_prefix: str = "homeassistant"):
        self.base = self._base = base_topic
        self.prefix = self._prefix = discovery_prefix

    @property
    def photo_topic(self) -> str:
        return f"{self._base}/alert/photo"

    @property
    def gate_photo_topic(self) -> str:
        return f"{self._base}/house/gate_vehicle/photo"

    @property
    def status_topic(self) -> str:
        return f"{self._base}/status"

    def app_status(self, online: bool) -> Message:
        return Message(self.status_topic, ONLINE if online else OFFLINE, True)

    def camera_status(self, camera_id: str, online: bool) -> Message:
        return Message(f"{self._base}/{camera_id}/status", ONLINE if online else OFFLINE, True)

    def state(self, camera_id: str, category: Category, present: bool) -> Message:
        return Message(f"{self._base}/{camera_id}/{category}/state", "ON" if present else "OFF", True)

    def _event(self, event: PresenceEvent, camera_name: str) -> str:
        ended = event.ended_at is not None
        return _json(
            {
                "schema": SCHEMA,
                "id": event.id,
                "type": "end" if ended else "start",
                "camera": event.camera_id,
                "camera_name": camera_name,
                "category": event.category,
                "label": event.label,
                "confidence": round(event.confidence, 2),
                "place": event.place,
                "started_at": _iso(event.started_at),
                "ended_at": _iso(event.ended_at),
                "duration_s": round(event.ended_at - event.started_at, 1) if ended else None,
            }
        )

    def attributes(self, event: PresenceEvent, camera_name: str) -> Message:
        topic = f"{self._base}/{event.camera_id}/{event.category}/attributes"
        return Message(topic, self._event(event, camera_name), True)

    def event(self, event: PresenceEvent, camera_name: str) -> list[Message]:
        return [
            self.attributes(event, camera_name),
            self.state(event.camera_id, event.category, event.ended_at is None),
            Message(f"{self._base}/{event.camera_id}/event", self._event(event, camera_name), False),
        ]

    def _house(self, topic: str, retain: bool, **fields) -> Message:
        return Message(f"{self._base}/house/{topic}", _json({"schema": SCHEMA, **fields}), retain)

    def people(self, state: HouseState) -> Message:
        return self._house(
            "person",
            True,
            **{place: place in state.places for place in Place},
            place=state.place,
            cameras=state.cameras,
            complete=state.complete,
        )

    def surveillance(self, state: HouseState) -> Message:
        return self._house("surveillance", True, complete=state.complete, offline=state.offline)

    def waiting(self, camera_id: str, camera_name: str, inside: bool, at: float) -> Message:
        """`property` : quelqu'un est déjà sur la propriété, peut-être un habitant qui sort."""
        return self._house(
            "gate",
            False,
            event_type="waiting",
            camera=camera_id,
            camera_name=camera_name,
            property=inside,
            at=_iso(at),
        )

    def car(self, spot: SpotState) -> Message:
        return self._house(
            f"car/{spot.spot_id}", True, name=spot.name, state=spot.car, since=_iso(spot.since)
        )

    def object(self, o: SpotState) -> Message:
        state = "home" if o.occupied else "away"
        return self._house(f"object/{o.spot_id}", True, name=o.name, state=state, since=_iso(o.since))

    def movement(self, m: Movement) -> Message:
        """Sans la plaque ; jamais conservé."""
        return self._house(
            "movement",
            False,
            event_type="arrival" if m.arrived else "departure",
            spot=m.spot_id,
            vehicle=m.vehicle,
            group=m.group,
            known=m.usual is True or m.group is not None,
            usual=m.usual,
            at=_iso(m.at),
        )

    def entrance(self, camera_id: str, entering: bool, ts: float) -> Message:
        """Avant même de savoir quelle voiture ; jamais conservé."""
        kind = "enter" if entering else "leave"
        return self._house("entrance", False, event_type=kind, camera=camera_id, at=_iso(ts))

    def gate_vehicle(self, v: GateVehicle | None) -> list[Message]:
        """État conservé sans la plaque ; si elle est lue, une copie non conservée la donne."""
        if v is None:
            keys = ("since", "type", "color", "vehicle", "text", "plate", "camera")
            empty = {"occupied": False, "delivery": False, **dict.fromkeys(keys)}
            return [self._house("gate_vehicle", True, **empty)]
        text = f"{v.name or vehicle_fr(v.kind, v.color)} au portail"
        if v.delivery and not v.name:
            text += ", sans doute une livraison"
        fields = {
            "occupied": True,
            "since": _iso(v.since),
            "type": v.kind,
            "color": v.color,
            "delivery": v.delivery,
            "vehicle": v.name,
            "text": text[0].upper() + text[1:],
            "camera": v.camera_id,
        }
        messages = [self._house("gate_vehicle", True, **fields, plate=None)]
        if v.plate:
            messages.append(self._house("gate_vehicle", False, **fields, plate=v.plate))
        return messages

    def gate_photo(self, image: bytes) -> Message:
        """Jamais conservée par le broker."""
        return Message(self.gate_photo_topic, image, False)

    def street_pass(self, p: StreetPass) -> Message:
        """Sans plaque ; jamais conservé."""
        text = f"{vehicle_fr(p.kind, p.color)} qui {'monte' if p.direction == 'up' else 'descend'}"
        return self._house(
            "traffic",
            False,
            event_type=p.direction,
            type=p.kind,
            color=p.color,
            text=text[0].upper() + text[1:],
            camera=p.camera_id,
            at=_iso(p.at),
        )

    def traffic_today(self, day: str, counts: dict[str, int]) -> Message:
        return self._house("traffic_today", True, date=day, **counts)

    def alert_photo(self, image: bytes) -> Message:
        """Jamais conservée par le broker."""
        return Message(self.photo_topic, image, False)

    def plate(self, passage: Passage, camera_name: str, vehicle: Vehicle | None) -> Message:
        """Jamais conservé par le broker : une plaque est une donnée personnelle."""
        payload = {
            "schema": SCHEMA,
            "id": passage.id,
            "camera": passage.camera_id,
            "camera_name": camera_name,
            "plate": passage.plate,
            "complete": passage.complete,
            "confidence": round(passage.confidence, 2),
            "readings": passage.readings,
            "known": vehicle is not None,
            "name": vehicle.name if vehicle else None,
            "group": vehicle.group if vehicle else None,
            "seen_at": _iso(passage.seen_at),
        }
        return Message(
            f"{self._base}/{passage.camera_id}/plate", json.dumps(payload, ensure_ascii=False), False
        )

    def spot(self, camera_id: str, camera_name: str, spot: SpotState) -> Message:
        payload = {
            "schema": SCHEMA,
            "camera": camera_id,
            "camera_name": camera_name,
            "spot": spot.spot_id,
            "name": spot.name,
            "occupied": spot.occupied,
            "since": _iso(spot.since),
            "vehicle": spot.vehicle,
            "usual": spot.usual,
            "visitor": spot.visitor,
        }
        return Message(
            f"{self._base}/{camera_id}/spot/{spot.spot_id}", json.dumps(payload, ensure_ascii=False), True
        )

    def spot_discovery(
        self, camera_id: str, camera_name: str, spot_id: str, name: str, enabled: bool
    ) -> Message:
        root = self._base.replace("/", "_")
        uid = f"{root}_{camera_id}_spot_{spot_id}"
        topic = f"{self._prefix}/binary_sensor/{uid}/config"
        if not enabled:
            return Message(topic, "", True)
        source = f"{self._base}/{camera_id}/spot/{spot_id}"
        config = {
            "name": name,
            "unique_id": uid,
            "state_topic": source,
            "value_template": ANY_CAR,
            "json_attributes_topic": source,
            "device_class": "occupancy",
            "icon": "mdi:car",
            "availability": [{"topic": self.status_topic}, {"topic": f"{self._base}/{camera_id}/status"}],
            "availability_mode": "all",
            "device": self._device(camera_id, camera_name),
        }
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

    def alert(self, alert: Alert, camera_name: str, photo: bool = False) -> Message:
        """Jamais conservée : une ancienne alerte ne doit pas se redéclencher à la connexion d'un client."""
        event = alert.event
        payload = {
            "schema": SCHEMA,
            "rule": alert.rule.id,
            "name": alert.rule.name,
            "camera": event.camera_id,
            "camera_name": camera_name,
            "category": event.category,
            "label": event.label,
            "confidence": round(event.confidence, 2),
            "place": event.place,
            "photo": self.photo_topic if photo else None,
            "event": event.id,
            "at": _iso(alert.at),
        }
        return Message(f"{self._base}/alert", json.dumps(payload, ensure_ascii=False), False)

    def alert_discovery(self, enabled: bool) -> Message:
        """Capteur Home Assistant dont la valeur est l'heure de la dernière alerte."""
        root = self._base.replace("/", "_")
        topic = f"{self._prefix}/sensor/{root}_alert/config"
        if not enabled:
            return Message(topic, "", True)
        source = f"{self._base}/alert"
        config = {
            "name": "Dernière alerte",
            "unique_id": f"{root}_alert",
            "state_topic": source,
            "value_template": "{{ value_json.at }}",
            "json_attributes_topic": source,
            "device_class": "timestamp",
            "icon": "mdi:alarm-light",
            "availability": [{"topic": self.status_topic}],
            "device": {"identifiers": [root], "name": "yolo-personn", "manufacturer": "yolo-personn"},
        }
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

    def plate_discovery(self, camera_id: str, camera_name: str, enabled: bool) -> Message:
        """Capteur Home Assistant dont la valeur est la dernière plaque lue."""
        root = self._base.replace("/", "_")
        uid = f"{root}_{camera_id}_plate"
        topic = f"{self._prefix}/sensor/{uid}/config"
        if not enabled:
            return Message(topic, "", True)
        source = f"{self._base}/{camera_id}/plate"
        config = {
            "name": "Plaque",
            "unique_id": uid,
            "state_topic": source,
            "value_template": "{{ value_json.plate }}",
            "json_attributes_topic": source,
            "force_update": True,
            "icon": "mdi:card-text",
            "availability": [{"topic": self.status_topic}, {"topic": f"{self._base}/{camera_id}/status"}],
            "availability_mode": "all",
            "device": self._device(camera_id, camera_name),
        }
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

    def _device(self, camera_id: str, camera_name: str) -> dict:
        return {
            "identifiers": [f"{self._base.replace('/', '_')}_{camera_id}"],
            "name": camera_name,
            "manufacturer": "yolo-personn",
        }

    def discovery(self, camera_id: str, camera_name: str, category: Category, enabled: bool) -> Message:
        """Déclaration Home Assistant ; un contenu vide supprime l'entité."""
        root = self._base.replace("/", "_")
        uid = f"{root}_{camera_id}_{category}"
        topic = f"{self._prefix}/binary_sensor/{uid}/config"
        if not enabled:
            return Message(topic, "", True)
        prefix = f"{self._base}/{camera_id}"
        config = {
            "name": NAMES[category],
            "unique_id": uid,
            "state_topic": f"{prefix}/{category}/state",
            "json_attributes_topic": f"{prefix}/{category}/attributes",
            "availability": [{"topic": self.status_topic}, {"topic": f"{prefix}/status"}],
            "availability_mode": "all",
            "icon": ICONS[category],
            "device": self._device(camera_id, camera_name),
        }
        if category is Category.PERSON:
            config["device_class"] = "occupancy"
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

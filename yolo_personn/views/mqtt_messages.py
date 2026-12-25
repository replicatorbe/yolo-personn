"""Mise en forme des messages MQTT. Contrat décrit dans docs/mqtt.md."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from yolo_personn.models.alerts import Alert
from yolo_personn.models.domain import Category, PresenceEvent
from yolo_personn.models.parking import SpotState
from yolo_personn.models.plates import Passage, Vehicle

SCHEMA = 1
ONLINE, OFFLINE = "online", "offline"
NAMES = {Category.PERSON: "Personne", Category.ANIMAL: "Animal", Category.VEHICLE: "Véhicule"}
ANY_CAR = "{{ 'ON' if value_json.occupied else 'OFF' }}"
# « None » : état inconnu pour Home Assistant
USUAL_CAR = (
    "{% if not value_json.occupied %}OFF{% elif value_json.usual is none %}None"
    "{% else %}{{ 'ON' if value_json.usual else 'OFF' }}{% endif %}"
)
ICONS = {Category.PERSON: "mdi:account", Category.ANIMAL: "mdi:paw", Category.VEHICLE: "mdi:car"}


@dataclass(frozen=True, slots=True)
class Message:
    topic: str
    payload: str
    retain: bool


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


class MqttView:
    def __init__(self, base_topic: str, discovery_prefix: str = "homeassistant"):
        self._base = base_topic
        self._prefix = discovery_prefix

    @property
    def status_topic(self) -> str:
        return f"{self._base}/status"

    def app_status(self, online: bool) -> Message:
        return Message(self.status_topic, ONLINE if online else OFFLINE, True)

    def camera_status(self, camera_id: str, online: bool) -> Message:
        return Message(f"{self._base}/{camera_id}/status", ONLINE if online else OFFLINE, True)

    def state(self, camera_id: str, category: Category, present: bool) -> Message:
        return Message(f"{self._base}/{camera_id}/{category}/state", "ON" if present else "OFF", True)

    def event(self, event: PresenceEvent, camera_name: str) -> list[Message]:
        ended = event.ended_at is not None
        payload = json.dumps(
            {
                "schema": SCHEMA,
                "id": event.id,
                "type": "end" if ended else "start",
                "camera": event.camera_id,
                "camera_name": camera_name,
                "category": event.category,
                "label": event.label,
                "confidence": round(event.confidence, 2),
                "started_at": _iso(event.started_at),
                "ended_at": _iso(event.ended_at),
                "duration_s": round(event.ended_at - event.started_at, 1) if ended else None,
            },
            ensure_ascii=False,
        )
        return [
            Message(f"{self._base}/{event.camera_id}/{event.category}/attributes", payload, True),
            self.state(event.camera_id, event.category, not ended),
            Message(f"{self._base}/{event.camera_id}/event", payload, False),
        ]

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
        self, camera_id: str, camera_name: str, spot_id: str, name: str, enabled: bool, by_plate: bool = False
    ) -> Message:
        """`by_plate` : le capteur suit la voiture habituelle, « inconnu » si elle n'est pas identifiée."""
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
            "value_template": USUAL_CAR if by_plate else ANY_CAR,
            "json_attributes_topic": source,
            "device_class": "occupancy",
            "icon": "mdi:car",
            "availability": [{"topic": self.status_topic}, {"topic": f"{self._base}/{camera_id}/status"}],
            "availability_mode": "all",
            "device": self._device(camera_id, camera_name),
        }
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

    def alert(self, alert: Alert, camera_name: str) -> Message:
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

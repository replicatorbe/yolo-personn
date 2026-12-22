"""Mise en forme des messages MQTT. Contrat décrit dans docs/mqtt.md."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from yolo_personn.models.domain import Category, PresenceEvent

SCHEMA = 1
ONLINE, OFFLINE = "online", "offline"
NAMES = {Category.PERSON: "Personne", Category.ANIMAL: "Animal", Category.VEHICLE: "Véhicule"}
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
            "device": {
                "identifiers": [f"{root}_{camera_id}"],
                "name": camera_name,
                "manufacturer": "yolo-personn",
            },
        }
        if category is Category.PERSON:
            config["device_class"] = "occupancy"
        return Message(topic, json.dumps(config, ensure_ascii=False), True)

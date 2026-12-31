"""Déclaration de l'appareil « Maison » dans Home Assistant."""

from __future__ import annotations

import json
from collections.abc import Iterable

from yolo_personn.views.mqtt_messages import Message, MqttView

CAR = "{{ {'home': 'ON', 'away': 'OFF'}.get(value_json.state, 'None') }}"  # « None » : état inconnu


def _flag(field: str) -> str:
    return "{{ 'ON' if value_json." + field + " else 'OFF' }}"


def house_discovery(
    view: MqttView,
    cars: Iterable[tuple[str, str, str]],
    enabled: bool,
    gate: bool = False,
    spots: bool = False,
    photo: bool = False,
    street: bool = False,
    objects: Iterable[tuple[str, str, str]] = (),
    traffic: bool = False,
    gate_vehicle: str = "",
    gate_photo: bool = False,
    entrance: bool = False,
) -> list[Message]:
    """`cars`, `objects` : caméra, identifiant et nom de chaque voiture ou objet suivi ;
    `gate_vehicle` : caméra qui surveille les véhicules au portail.

    Un contenu vide supprime l'entité.
    """
    root = view.base.replace("/", "_")
    house = f"{view.base}/house"

    def entity(kind: str, key: str, wanted: bool, name: str, topic: str, camera: str = "", **more) -> Message:
        uid = f"{root}_house_{key}"
        if not (enabled and wanted):
            return Message(f"{view.prefix}/{kind}/{uid}/config", "", True)
        availability = [{"topic": view.status_topic}]
        if camera:
            availability.append({"topic": f"{view.base}/{camera}/status"})
        config = {
            "name": name,
            "unique_id": uid,
            "availability": availability,
            "availability_mode": "all",
            "device": {"identifiers": [f"{root}_house"], "name": "Maison", "manufacturer": "yolo-personn"},
            **({"image_topic": topic} if kind == "image" else {"state_topic": topic}),
            **more,
        }
        return Message(f"{view.prefix}/{kind}/{uid}/config", json.dumps(config, ensure_ascii=False), True)

    def sensor(key: str, wanted: bool, name: str, topic: str, field: str, **more) -> Message:
        extra = {"value_template": _flag(field), "json_attributes_topic": topic, **more}
        return entity("binary_sensor", key, wanted, name, topic, **extra)

    person = f"{house}/person"
    return [
        sensor(
            "property",
            True,
            "Personne sur la propriété",
            person,
            "property",
            device_class="occupancy",
            icon="mdi:home-account",
        ),
        sensor(
            "gate",
            gate,
            "Personne au portail",
            person,
            "gate",
            device_class="occupancy",
            icon="mdi:gate",
        ),
        sensor(
            "street",
            street,
            "Personne dans la rue",
            person,
            "street",
            device_class="occupancy",
            icon="mdi:walk",
        ),
        sensor(
            "surveillance",
            True,
            "Surveillance complète",
            f"{house}/surveillance",
            "complete",
            device_class="connectivity",
        ),
        entity(
            "event",
            "waiting",
            gate,
            "Quelqu'un attend au portail",
            f"{house}/gate",
            event_types=["waiting"],
            icon="mdi:account-clock",
        ),
        entity(
            "binary_sensor",
            "gate_vehicle",
            bool(gate_vehicle),
            "Véhicule au portail",
            f"{house}/gate_vehicle",
            gate_vehicle,
            value_template=_flag("occupied"),
            json_attributes_topic=f"{house}/gate_vehicle",
            device_class="occupancy",
            icon="mdi:car-clock",
        ),
        entity(
            "image",
            "gate_vehicle_photo",
            bool(gate_vehicle) and gate_photo,
            "Photo du véhicule au portail",
            view.gate_photo_topic,
            content_type="image/jpeg",
        ),
        entity(
            "event",
            "entrance",
            entrance,
            "Voiture au passage du portail",
            f"{house}/entrance",
            event_types=["enter", "leave"],
            icon="mdi:gate-arrow-right",
        ),
        entity(
            "event",
            "movement",
            spots,
            "Arrivée ou départ",
            f"{house}/movement",
            event_types=["arrival", "departure"],
            icon="mdi:car-arrow-right",
        ),
        entity(
            "event",
            "traffic",
            traffic,
            "Véhicule dans la rue",
            f"{house}/traffic",
            event_types=["up", "down"],
            icon="mdi:road-variant",
        ),
        *(
            entity(
                "sensor",
                f"traffic_{key}",
                traffic,
                name,
                f"{house}/traffic_today",
                value_template="{{ value_json." + key + " }}",
                state_class="total_increasing",
                icon=icon,
            )
            for key, name, icon in (
                ("up", "Montées aujourd'hui", "mdi:arrow-up-bold"),
                ("down", "Descentes aujourd'hui", "mdi:arrow-down-bold"),
            )
        ),
        entity(
            "image",
            "alert_photo",
            photo,
            "Photo de la dernière alerte",
            view.photo_topic,
            content_type="image/jpeg",
        ),
        *(
            entity(
                "binary_sensor",
                f"{kind}_{key}",
                True,
                name,
                f"{house}/{kind}/{key}",
                camera,
                value_template=CAR,
                json_attributes_topic=f"{house}/{kind}/{key}",
                device_class="presence",
                icon=icon,
            )
            for kind, icon, followed in (("car", "mdi:car", cars), ("object", "mdi:truck-trailer", objects))
            for camera, key, name in followed
        ),
    ]

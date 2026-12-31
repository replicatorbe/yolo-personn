"""Transport MQTT : reconnexion automatique et republication des états conservés."""

from __future__ import annotations

import logging
import threading
from typing import Protocol

import paho.mqtt.client as mqtt

from yolo_personn.config import MqttConfig
from yolo_personn.views.mqtt_messages import Message

log = logging.getLogger(__name__)


class Transport(Protocol):
    def start(self) -> None: ...

    def send(self, message: Message) -> None: ...

    def stop(self) -> None: ...


class ConsoleTransport:
    """Affiche les messages au lieu de les envoyer."""

    def start(self) -> None:
        pass

    def send(self, message: Message) -> None:
        payload = message.payload
        text = f"({len(payload)} octets)" if isinstance(payload, bytes) else payload
        print(f"{message.topic} {text}", flush=True)

    def stop(self) -> None:
        pass


class MqttTransport:
    def __init__(
        self, config: MqttConfig, online: Message, offline: Message, client: mqtt.Client | None = None
    ):
        self._config = config
        self._offline = offline
        self._retained: dict[str, Message] = {online.topic: online}
        self._connected = False
        self._lock = threading.RLock()
        self._client = client or mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if config.username:
            password = config.password.get_secret_value() if config.password else None
            self._client.username_pw_set(config.username, password)
        self._client.will_set(offline.topic, offline.payload, qos=1, retain=True)
        self._client.reconnect_delay_set(1, 30)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect

    def start(self) -> None:
        self._client.connect_async(self._config.host, self._config.port, keepalive=20)
        self._client.loop_start()

    def _publish(self, message: Message) -> mqtt.MQTTMessageInfo:
        # Un état sans accusé de réception : sinon, après une coupure, la bibliothèque renverrait les anciens
        # derrière les bons. Un événement, une alerte surtout, ne doit pas se perdre : il porte son heure.
        qos = 0 if message.retain else 1
        return self._client.publish(message.topic, message.payload, qos=qos, retain=message.retain)

    def _on_connect(self, _client, _userdata, _flags, reason, _properties) -> None:
        if reason.is_failure:
            log.error("broker MQTT : connexion refusée (%s)", reason)
            return
        log.info("broker MQTT : connecté")
        with self._lock:
            self._connected = True
            for message in self._retained.values():
                self._publish(message)

    def _on_disconnect(self, _client, _userdata, _flags, reason, _properties) -> None:
        with self._lock:
            was_connected, self._connected = self._connected, False
        if was_connected and reason.is_failure:
            log.warning("broker MQTT : déconnecté (%s), reconnexion automatique", reason)

    def send(self, message: Message) -> None:
        with self._lock:
            if message.retain:
                self._retained[message.topic] = message
            # hors connexion, un événement est abandonné : rejoué plus tard, il créerait une fausse alerte
            if self._connected:
                self._publish(message)

    def stop(self) -> None:
        with self._lock:
            info = self._publish(self._offline) if self._connected else None
        if info is not None:
            try:
                info.wait_for_publish(timeout=3)
            except RuntimeError:
                log.warning("broker MQTT : arrêt non annoncé")
        self._client.disconnect()
        self._client.loop_stop()

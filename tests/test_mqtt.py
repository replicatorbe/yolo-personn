from types import SimpleNamespace
from unittest.mock import MagicMock

from yolo_personn.config import MqttConfig
from yolo_personn.services.mqtt import MqttTransport
from yolo_personn.views.mqtt_messages import Message, MqttView

OK, KO = SimpleNamespace(is_failure=False), SimpleNamespace(is_failure=True)
VIEW = MqttView("base")


def make():
    client = MagicMock()
    transport = MqttTransport(MqttConfig(host="h"), VIEW.app_status(True), VIEW.app_status(False), client)
    return transport, client


def published(client):
    return [(c.args[0], c.args[1]) for c in client.publish.call_args_list]


def test_offline_is_registered_as_will():
    _, client = make()
    client.will_set.assert_called_once_with("base/status", "offline", qos=1, retain=True)


def test_reconnection_republishes_latest_states_but_not_events():
    transport, client = make()
    transport.send(Message("s", "ON", True))
    transport.send(Message("s", "OFF", True))
    transport.send(Message("e", "missed", False))
    assert published(client) == []
    client.on_connect(None, None, None, OK, None)
    assert published(client) == [("base/status", "online"), ("s", "OFF")]
    client.publish.reset_mock()
    client.on_disconnect(None, None, None, KO, None)
    transport.send(Message("s", "ON", True))
    client.on_connect(None, None, None, OK, None)
    assert published(client) == [("base/status", "online"), ("s", "ON")]


def test_refused_connection_publishes_nothing():
    transport, client = make()
    client.on_connect(None, None, None, KO, None)
    transport.send(Message("s", "ON", True))
    assert published(client) == []


def test_clean_stop_announces_offline():
    transport, client = make()
    client.on_connect(None, None, None, OK, None)
    transport.stop()
    assert published(client)[-1] == ("base/status", "offline")


def test_only_events_wait_for_an_acknowledgement():
    """Un état non confirmé serait renvoyé après une coupure, derrière le bon."""
    transport, client = make()
    client.on_connect(None, None, None, OK, None)
    transport.send(Message("s", "ON", True))
    transport.send(Message("e", "alerte", False))
    assert [(c.args[0], c.kwargs["qos"]) for c in client.publish.call_args_list[1:]] == [("s", 0), ("e", 1)]

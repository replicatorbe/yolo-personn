import json

from yolo_personn.models.domain import Category, PresenceEvent
from yolo_personn.views.mqtt_messages import MqttView

VIEW = MqttView("base")


def test_event_messages_follow_the_contract():
    event = PresenceEvent("cam", Category.ANIMAL, "cat", 0.8123, 1000, 1012, id="abc")
    attributes, state, start = VIEW.event(event, "Entrée")
    assert (state.topic, state.payload, state.retain) == ("base/cam/animal/state", "ON", True)
    assert attributes.topic == "base/cam/animal/attributes" and attributes.retain
    assert start.topic == "base/cam/event" and not start.retain
    body = json.loads(start.payload)
    assert body["type"] == "start" and body["duration_s"] is None and body["confidence"] == 0.81

    event.ended_at = 1012
    _, state, end = VIEW.event(event, "Entrée")
    body = json.loads(end.payload)
    assert state.payload == "OFF"
    assert (body["type"], body["id"], body["duration_s"], body["camera_name"]) == ("end", "abc", 12, "Entrée")


def test_discovery_points_to_published_topics_and_can_be_removed():
    message = VIEW.discovery("cam", "Entrée", Category.PERSON, True)
    body = json.loads(message.payload)
    assert message.topic == "homeassistant/binary_sensor/base_cam_person/config" and message.retain
    assert body["state_topic"] == VIEW.state("cam", Category.PERSON, True).topic
    topics = [a["topic"] for a in body["availability"]]
    assert topics == [VIEW.app_status(True).topic, VIEW.camera_status("cam", True).topic]
    removed = VIEW.discovery("cam", "Entrée", Category.PERSON, False)
    assert (removed.topic, removed.payload, removed.retain) == (message.topic, "", True)

import json

import cv2
import numpy as np
import pytest
from helpers import det
from jinja2 import Template
from test_controller import make

from yolo_personn.config import ConfigError, load_config
from yolo_personn.models.domain import Category
from yolo_personn.models.gate_stay import GateVehicle
from yolo_personn.models.plates import Passage
from yolo_personn.services.video import Frame
from yolo_personn.views.home_assistant import house_discovery
from yolo_personn.views.mqtt_messages import MqttView

# image de 100 × 100 : intérieur à gauche, gravier au milieu, route à droite
IMAGE = np.full((100, 100, 3), 200, np.uint8)
GRAVEL = [[(0.3, 0.6), (0.7, 0.6), (0.7, 1), (0.3, 1)]]
SETTINGS = {
    "gate_zone": [[(0, 0.6), (0.7, 0.6), (0.7, 1), (0, 1)]],
    "gate_vehicle": {"zone": GRAVEL},
}
VIEW = MqttView("base")


def car(x, w=40, label="car"):
    return det(Category.VEHICLE, x=x, y=60, w=w, h=30, label=label)


PERSON = det(x=30, y=40, w=20, h=60)


class Script:
    def __init__(self, steps):
        self._steps = iter(steps)

    def detect(self, image, min_confidence):
        return next(self._steps, [])


def play(steps, **more):
    """Une image par seconde ; rend les états publiés après l'état initial."""
    camera, transport = make([Frame(IMAGE, 1000 + i) for i in range(len(steps))], Script(steps), **SETTINGS)
    for name, value in more.items():
        setattr(camera, name, value)
    camera.run()
    states = [json.loads(m) for m in transport.on("house/gate_vehicle")]
    assert states[0]["occupied"] is False
    return states[1:], transport


FROM_STREET = [[car(80, 20)], [car(65)], [car(50)]]
PARKED = [[car(32)]]


def test_a_visitor_is_told_after_the_wait_then_until_the_departure():
    states, transport = play(FROM_STREET + PARKED * 200 + [[car(60)], [car(80, 20)]] + [[]] * 30)
    assert [s["occupied"] for s in states] == [True, False]
    assert (states[0]["color"], states[0]["camera"]) == ("white", "cam")
    assert states[0]["text"] == "Véhicule blanc au portail"
    assert all(m.retain for m in transport.messages if m.topic.endswith("gate_vehicle"))


@pytest.mark.parametrize(
    "steps",
    [
        [[car(x)] for x in range(90, 0, -10)],  # passe sans s'arrêter
        FROM_STREET + PARKED * 7 + [[]] * 10,  # arrêt trop court
        [[car(66, 34)]] * 60,  # sur la route, à côté
        [[car(0, 25)]] * 60,  # garé derrière le portail ouvert
        [[car(0, 25)], [car(8)], *(PARKED * 60)],  # sort de chez moi et attend
        FROM_STREET + [[det(Category.VEHICLE, x=40, y=60, w=20, h=30, label="bicycle")]] * 60,
    ],
)
def test_nothing_else_is_told(steps):
    assert play(steps)[0] == []


def test_a_missed_detection_or_someone_in_front_is_not_a_departure():
    states, _ = play(FROM_STREET + PARKED * 15 + [[]] * 15 + PARKED * 5 + [[PERSON]] * 120 + PARKED * 5)
    assert [s["occupied"] for s in states] == [True]


def test_a_long_vehicle_already_there_at_startup_is_told():
    """Son milieu tombe hors du gravier, comme s'il sortait de chez moi."""
    assert [s["occupied"] for s in play([[car(0, 55)]] * 20)[0]] == [True]
    assert play([[]] + [[car(0, 55)]] * 20)[0] == []


class Plates:
    """Rend une plaque sur la 15e image."""

    parked_tracks = frozenset()

    def __init__(self, plate):
        self._plate, self._count = plate, 0

    def update(self, image, tracks, ts):
        self._count += 1
        if self._count != 15:
            return []
        passage = Passage("cam", ts, self._plate, 0.9, 5)
        passage.track_id = tracks[0].id
        return [passage]

    def close(self):
        return []

    def photo(self, passage):
        return None

    def reset_scene(self): ...


def test_a_plate_is_sent_but_never_kept_and_hides_our_own_cars():
    states, transport = play(FROM_STREET + PARKED * 20, _plates=Plates("1ABC234"))
    assert [s["plate"] for s in states] == [None, None, "1ABC234"]
    assert not any(m.retain and "1ABC234" in str(m.payload) for m in transport.messages)

    camera, transport = make(
        [Frame(IMAGE, 1000 + i) for i in range(23)], Script(FROM_STREET + PARKED * 20), **SETTINGS
    )
    camera._plates = Plates("1ABC234")
    camera._parked.expect("1-ABC-234")
    camera.run()
    states = [json.loads(m)["occupied"] for m in transport.on("house/gate_vehicle")]
    assert states == [False, True, False]


def test_photo_only_if_allowed_and_before_the_state():
    assert play(FROM_STREET + PARKED * 12)[1].on("gate_vehicle/photo") == []
    _, transport = play(FROM_STREET + PARKED * 12, _alert_photo=True)
    (photo,) = [m for m in transport.messages if m.topic.endswith("gate_vehicle/photo")]
    assert not photo.retain
    assert cv2.imdecode(np.frombuffer(photo.payload, np.uint8), 1) is not None
    topics = [m.topic for m in transport.messages if "gate_vehicle" in m.topic]
    assert topics[-2:] == ["base/house/gate_vehicle/photo", "base/house/gate_vehicle"]


def test_messages_and_home_assistant():
    def body(**fields):
        return json.loads(VIEW.gate_vehicle(GateVehicle("cam", 0, **fields))[0].payload)

    van = body(kind="van", color="white")
    assert van["delivery"] and van["text"] == "Camionnette blanche au portail, sans doute une livraison"
    assert body(kind="van", color="white", name="Mamie")["text"] == "Mamie au portail"
    (empty,) = VIEW.gate_vehicle(None)
    assert json.loads(empty.payload).keys() == van.keys()

    messages = house_discovery(VIEW, [], True, gate_vehicle="cam", gate_photo=True)
    configs = {m.topic.split("/")[2]: json.loads(m.payload) for m in messages if m.payload}
    sensor = configs["base_house_gate_vehicle"]
    assert Template(sensor["value_template"]).render(value_json=van) == "ON"
    assert configs["base_house_gate_vehicle_photo"]["image_topic"] == VIEW.gate_photo_topic
    assert not any("gate_vehicle" in m.topic and m.payload for m in house_discovery(VIEW, [], True))


@pytest.mark.parametrize(
    "line", ["", "\n    gate_zone: [[[0, 0], [1, 0], [1, 1]]]\n    confidence: {person: 0.5}"]
)
def test_configuration_is_checked(tmp_path, line):
    path = tmp_path / "config.yaml"
    path.write_text(
        "mqtt: {host: broker}\ncameras:\n  - id: a\n    name: A\n    url: rtsp://x\n"
        "    gate_vehicle: {zone: [[[0, 0], [1, 0], [1, 1]]]}" + line,
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(path)

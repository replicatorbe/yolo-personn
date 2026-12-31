import json

import numpy as np
import pytest
from helpers import FakeTransport, det
from test_controller import ListSource

from yolo_personn.config import CameraConfig, ConfigError, load_config
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category
from yolo_personn.models.repository import Repository
from yolo_personn.services.video import Frame
from yolo_personn.views.home_assistant import house_discovery
from yolo_personn.views.mqtt_messages import MqttView

VIEW = MqttView("base")
IMAGE = np.zeros((360, 640, 3), np.uint8)
ZONE = [[(0, 0.6), (0.12, 0.6), (0.12, 1), (0, 1)]]
# bords gauche et droit de la voiture, en part de la largeur
ENTERING = [(0.8 - 0.05 * i, min(1.0, 1.3 - 0.05 * i)) for i in range(17)] + [
    (0, 0.45 - 0.05 * i) for i in range(6)
]


class Scenes:
    def __init__(self, cars):
        self._cars = iter(cars)

    def detect(self, image, min_confidence):
        return [
            det(Category.VEHICLE, x=a * 640, y=180, w=(b - a) * 640, h=170, conf=0.9)
            for a, b in next(self._cars)
        ]


def play(*cars, gap=1 / 6):
    """Chaque voiture : ses bords à chaque image. Rend les passages annoncés."""
    scenes = [list(scene) for scene in zip(*cars, strict=True)]
    transport = FakeTransport()
    config = CameraConfig(id="cam", name="Cam", url="x", entrance={"zone": ZONE})
    frames = []
    for i in range(len(scenes)):  # une image changeante : chacune est analysée
        moving = IMAGE.copy()
        moving[:120, :120] = 40 * (i % 2)
        frames.append(Frame(moving, 100 + i * gap))
    CameraController(
        config, ListSource(frames), Scenes(scenes), transport, VIEW, Repository(":memory:")
    ).run()
    assert not any(m.retain for m in transport.messages if m.topic.endswith("house/entrance"))
    return [json.loads(m) for m in transport.on("house/entrance")]


def test_car_is_told_as_soon_as_it_crosses_the_gate():
    (entered,) = play(ENTERING)
    assert (entered["event_type"], entered["camera"]) == ("enter", "cam")
    (left,) = play([edges for edges in ENTERING[::-1] for _ in range(3)])  # on sort plus lentement
    assert left["event_type"] == "leave"


def test_street_and_visitors_in_front_of_the_gate_do_not_cross():
    street = [(0.4 + 0.03 * i, 0.55 + 0.04 * i) for i in range(11)]
    assert play(street) == play(street[::-1]) == []
    visitor = ENTERING[:12] + [(0.2, 0.7)] * 30
    assert play(visitor + visitor[::-1]) == []


def test_parked_car_beside_an_arrival_changes_nothing():
    assert play([(0, 0.1)] * 60) == []
    assert [e["event_type"] for e in play(ENTERING[:20], [(0, 0.08)] * 20)] == ["enter"]


def test_shaking_box_tells_a_single_crossing():
    shaken = [(a + 0.2, b) if i % 4 == 0 and 0 < a < 0.3 else (a, b) for i, (a, b) in enumerate(ENTERING)]
    assert len(play(shaken)) == 1


def test_home_assistant_event():
    configs = {
        m.topic.split("/")[-2]: json.loads(m.payload)
        for m in house_discovery(VIEW, [], True, entrance=True)
        if m.payload
    }
    assert configs["base_house_entrance"]["event_types"] == ["enter", "leave"]
    assert not any("entrance" in m.topic and m.payload for m in house_discovery(VIEW, [], True))


def test_entrance_needs_vehicles(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "mqtt: {host: h}\ncameras: [{id: c, name: C, url: x, confidence: {person: 0.5}, "
        "entrance: {zone: [[[0, 0], [1, 0], [1, 1]]]}}]"
    )
    with pytest.raises(ConfigError, match="entrance"):
        load_config(path)

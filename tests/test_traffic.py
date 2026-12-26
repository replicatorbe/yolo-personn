import json

import numpy as np
import pytest
from helpers import FakeTransport, det
from jinja2 import Template
from test_controller import make

from yolo_personn.config import ConfigError, load_config
from yolo_personn.models.domain import Category
from yolo_personn.models.repository import Repository
from yolo_personn.models.traffic import Journey, StreetPass
from yolo_personn.services.house_reporter import HouseReporter
from yolo_personn.services.vehicle_look import VehicleLook, color_of, is_dark
from yolo_personn.services.video import Frame
from yolo_personn.views.home_assistant import house_discovery
from yolo_personn.views.mqtt_messages import MqttView

DAY, NIGHT = (np.full((576, 704, 3), v, np.uint8) for v in (140, 60))
VIEW = MqttView("base")


def travel(feet, step=0.2):
    journey = Journey(0, feet[0])
    for i, foot in enumerate(feet):
        journey.add(foot, i * step)
    return journey.approaching


def test_direction_comes_from_a_steady_move():
    assert travel([0.55, 0.60, 0.68, 0.8]) is True
    assert travel([0.8, 0.68, 0.60, 0.55]) is False
    assert travel([0.53, 0.55, 0.52, 0.54] * 20) is None
    assert travel([0.5, 0.62, 0.45, 0.60]) is None  # deux voitures garées détectées tour à tour
    assert travel([0.5 + 0.002 * i for i in range(100)], step=1) is None  # dérive lente


class Road:
    """Rend les véhicules prévus, une liste par image."""

    def __init__(self, steps):
        self._steps = iter(steps)

    def detect(self, image, min_confidence):
        return next(self._steps, [])


def car(foot, x=300, label="car"):
    """Plus proche, donc plus bas et plus grand."""
    width = 700 * (foot - 0.45)
    return det(Category.VEHICLE, x=x, y=foot * 576 - width / 2, w=width, h=width / 2, label=label)


def street(feet, image=DAY, x=300, gap=(), **settings):
    steps = [[] if i in gap else [car(f, x)] for i, f in enumerate(feet)] + [[]] * 20
    frames = []
    for i in range(len(steps)):  # une image changeante : chacune est analysée
        moving = image.copy()
        moving[:200, :200] += np.uint8(40 * (i % 2))
        frames.append(Frame(moving, 1000 + 0.25 * i))
    settings = {"traffic": {"approaching": "up"}, "gate_zone": [[(0, 0.5), (0.2, 0.5), (0.2, 1), (0, 1)]]}
    camera, transport = make(frames, Road(steps), **settings)
    camera.run()
    return [json.loads(m) for m in transport.on("house/traffic")], transport


UP = [0.56 + 0.025 * i for i in range(14)]


def test_each_vehicle_is_told_once_with_its_direction():
    (up,), transport = street(UP)
    assert (up["event_type"], up["camera"], up["color"]) == ("up", "cam", "gray")
    assert up["text"].endswith("qui monte")
    (down,), _ = street(UP[::-1])
    assert down["event_type"] == "down"
    today = [json.loads(m) for m in transport.on("traffic_today")]
    assert (today[-1]["up"], today[-1]["down"]) == (1, 0)
    assert not any(m.retain for m in transport.messages if m.topic.endswith("house/traffic"))


def test_parked_cars_and_cars_entering_the_gate_are_not_street_traffic():
    assert street([0.56] * 40)[0] == []
    assert street(UP, x=-60)[0] == []


def test_color_is_unknown_at_night():
    (night,), _ = street(UP, NIGHT)
    assert (night["type"], night["color"], night["text"]) == (None, None, "Véhicule qui monte")
    assert is_dark(NIGHT) and not is_dark(DAY)


@pytest.mark.parametrize(
    ("bgr", "name"),
    [
        ((30, 30, 30), "black"),
        ((125, 120, 120), "gray"),
        ((200, 200, 200), "white"),
        ((30, 30, 180), "red"),
        ((170, 70, 20), "blue"),
        ((40, 140, 40), "green"),
        ((20, 200, 220), "yellow"),
    ],
)
def test_color(bgr, name):
    assert color_of(np.full((100, 200, 3), bgr, np.uint8)) == name


def test_detector_label_is_kept_for_two_wheelers_only():
    class Body:
        def of(self, vehicle):
            return "van"

    look, white = VehicleLook(Body()), np.full((50, 100, 3), 200, np.uint8)
    assert look.describe(white, "truck", False) == ("van", "white")
    assert look.describe(white, "bicycle", False) == ("bicycle", None)
    assert look.describe(white, "car", True) == (None, None)


def test_counters_are_kept_and_sent_only_when_they_change():
    repository, transport = Repository(":memory:"), FakeTransport()
    for at, direction in ((10, "up"), (20, "up"), (30, "down"), (5, "down")):
        repository.add_street_pass(StreetPass("cam", at, direction, "suv", "red"))
    counts = repository.count_traffic(10)
    assert counts == {"up": 2, "down": 1}
    house = HouseReporter(transport, VIEW, ["cam"])
    for day in ("2026-01-15", "2026-01-15", "2026-01-16"):
        house.traffic_today(day, counts)
    assert len(transport.messages) == 2 and all(m.retain for m in transport.messages)
    assert repository.purge_history(100) == 4


def test_home_assistant_entities_and_french_text():
    messages = house_discovery(VIEW, [], True, traffic=True)
    configs = {m.topic.split("/")[2]: json.loads(m.payload) for m in messages if m.payload}
    body = json.loads(VIEW.street_pass(StreetPass("cam", 0, "down", "van", "white")).payload)
    assert body["text"] == "Camionnette blanche qui descend"
    assert body["event_type"] in configs["base_house_traffic"]["event_types"]
    template = configs["base_house_traffic_up"]["value_template"]
    today = json.loads(VIEW.traffic_today("2026-01-15", {"up": 3, "down": 1}).payload)
    assert Template(template).render(value_json=today) == "3"


def test_traffic_needs_to_know_where_the_street_is(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("mqtt: {host: h}\ncameras: [{id: c, name: C, url: x, traffic: {approaching: up}}]")
    with pytest.raises(ConfigError, match="gate_zone"):
        load_config(path)

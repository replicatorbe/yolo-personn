import json

import pytest
from helpers import FakeTransport, det
from jinja2 import Template
from test_controller import make, still

from yolo_personn.config import AlertConfig, CameraConfig, ConfigError, load_config
from yolo_personn.models.alerts import AlertBook
from yolo_personn.models.domain import Category
from yolo_personn.models.house import GateWatch, House, Place, PlaceFinder, closest
from yolo_personn.models.parking import SpotState
from yolo_personn.services.house_reporter import HouseReporter
from yolo_personn.views.home_assistant import house_discovery
from yolo_personn.views.mqtt_messages import MqttView

HOME, GATE, STREET = Place.PROPERTY, Place.GATE, Place.STREET
LOW = [[(0, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)]]
RIGHT = [[(0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)]]
VIEW = MqttView("base")


class Walk:
    """Une détection par image analysée, une image par seconde."""

    def __init__(self, *people):
        self._people = iter(people)

    def detect(self, image, min_confidence):
        return next(self._people, [])


def test_place_depends_on_the_drawn_zones():
    assert PlaceFinder([], []).at((0.5, 0.1)) is HOME
    both = PlaceFinder(LOW, RIGHT)
    assert [both.at(p) for p in ((0.2, 0.9), (0.8, 0.9), (0.5, 0.1), (0.2, 1.0))] == [
        HOME,
        GATE,
        STREET,
        HOME,
    ]
    # vue de l'extérieur : jamais « sur la propriété »
    assert PlaceFinder([], RIGHT).at((0.2, 0.9)) is STREET
    assert closest([STREET, None, GATE]) is GATE and closest([None]) is None


def test_house_gathers_cameras_and_forgets_after_a_while():
    house = House(["a", "b"])
    assert house.state(0).offline == ("a", "b")
    house.set_online("a", True)
    house.seen("a", STREET, until=10)
    house.seen("b", HOME, until=15)
    state = house.state(5)
    assert (state.place, state.cameras, state.complete) == (HOME, ("b",), False)
    assert house.state(12).places == {HOME}
    assert house.state(16).place is None


def test_someone_waiting_at_the_gate_is_told_once():
    watch = GateWatch(4)
    assert [t for t in range(100, 130) if watch.update([1], t)] == [104]
    assert not GateWatch(4).update([1], 0)
    # des passants différents, ou qui ne font que traverser, n'attendent pas
    crowd = GateWatch(4)
    assert not any(crowd.update([t // 3], t) for t in range(30))
    hidden = GateWatch(4)
    assert [t for t in range(10) if hidden.update([1] if t % 2 == 0 else [], t)] == [4]


def test_reporter_sends_only_changes():
    transport = FakeTransport()
    house = HouseReporter(transport, VIEW, ["a"])
    house.set_online("a", True, 0)
    for ts in range(5):
        house.people("a", [HOME], ts, 10)
    house.people("a", [], 20, 10)
    house.close(21)
    told = [json.loads(m) for m in transport.on("house/person")]
    assert [(b["property"], b["place"], b["cameras"], b["complete"]) for b in told] == [
        (False, None, [], True),
        (True, "property", ["a"], True),
        (False, None, [], True),
        (False, None, [], False),
    ]
    assert [json.loads(m)["offline"] for m in transport.on("surveillance")] == [[], ["a"]]
    assert all(m.retain for m in transport.messages)


def walk(steps, **settings):
    """Une personne dont les pieds suivent ces positions, sur une image de 704 x 576."""
    people = [[det(x=x, y=y, w=60, h=120)] for x, y in steps]
    camera, transport = make(still(len(steps), 1), Walk(*people), **settings)
    camera.run()
    return transport


STREET_WALK = [(20 + 4 * i, 10) for i in range(20)]
WAIT = [(500 + i % 2, 280) for i in range(24)]
ENTER = [(430 - 25 * i, 280) for i in range(14)]


def test_street_then_gate_then_property():
    zones = {"property_zone": LOW, "gate_zone": RIGHT, "gate_wait_s": 4}
    transport = walk(STREET_WALK, **zones)
    assert not transport.on("house/gate")
    assert {json.loads(m)["place"] for m in transport.on("house/person")} == {None, "street"}
    assert {json.loads(m)["place"] for m in transport.on("cam/event")} == {"street"}

    transport = walk(WAIT, **zones)
    (waiting,) = [json.loads(m) for m in transport.on("house/gate")]
    assert (waiting["event_type"], waiting["camera"], waiting["property"]) == ("waiting", "cam", False)

    transport = walk(ENTER, **zones)
    assert not transport.on("house/gate")
    start, end = [json.loads(m) for m in transport.on("cam/event")]
    assert (start["place"], end["place"]) == ("gate", "property")
    # l'entrée est connue avant la fin de la présence
    before_end = [json.loads(m) for m in transport.on("person/attributes")][:-1]
    assert before_end[-1]["place"] == "property"


@pytest.mark.parametrize("wanted", [True, False])
def test_alert_comes_with_its_photo_only_if_asked(wanted):
    rule = AlertConfig(id="r", name="R").rule()
    people = [[det(x=100 + i, w=20, h=40)] for i in range(12)]
    camera, transport = make(still(12, 1), Walk(*people))
    camera._alerts, camera._alert_photo = AlertBook([rule]), wanted
    camera.run()
    topics = [m.topic for m in transport.messages if m.topic.startswith("base/alert")]
    assert topics == (["base/alert/photo", "base/alert"] if wanted else ["base/alert"])
    alert = json.loads(transport.on("base/alert")[0])
    assert alert["photo"] == ("base/alert/photo" if wanted else None) and alert["place"] == "property"
    photos = [m for m in transport.messages if m.topic.endswith("photo")]
    assert all(m.payload[:2] == b"\xff\xd8" and not m.retain for m in photos)


def test_statue_is_ignored_but_not_a_person_in_front_of_it():
    decor = [(0.5, 0.5, 0.65, 0.85)]
    statue = [[det(x=380 + i % 2, y=350, w=20, h=40)] for i in range(12)]
    camera, transport = make(still(12, 1), Walk(*statue), decor=decor)
    camera.run()
    assert not transport.on("cam/event")
    person = [[det(x=370 + i, y=200, w=60, h=250)] for i in range(12)]
    camera, transport = make(still(12, 1), Walk(*person), decor=decor)
    camera.run()
    assert transport.on("cam/event")


def test_home_assistant_entities():
    wanted = {
        "gate": True,
        "spots": True,
        "photo": True,
        "street": True,
        "objects": [("cam", "r", "Remorque")],
    }
    messages = house_discovery(VIEW, [("cam", "a", "Voiture")], True, **wanted)
    configs = {m.topic.split("/")[2]: json.loads(m.payload) for m in messages if m.payload}
    assert len(configs) == 9 and all(m.retain for m in messages)
    assert {c["device"]["name"] for c in configs.values()} == {"Maison"}
    assert configs["base_house_alert_photo"]["image_topic"] == VIEW.alert_photo(b"").topic
    street = Template(configs["base_house_street"]["value_template"])
    assert street.render(value_json={"street": True, "property": False}) == "ON"
    trailer = VIEW.object(SpotState("r", "Remorque", True, None))
    assert configs["base_house_object_r"]["state_topic"] == trailer.topic == "base/house/object/r"
    assert json.loads(trailer.payload)["state"] == "home" and trailer.retain
    car = configs["base_house_car_a"]
    states = []
    for occupied, usual in ((True, True), (False, None), (True, False), (True, None)):
        message = VIEW.car(SpotState("a", "Voiture", occupied, None, True, None, usual))
        assert message.topic == car["state_topic"] and message.retain
        states.append(Template(car["value_template"]).render(value_json=json.loads(message.payload)))
    assert states == ["ON", "OFF", "OFF", "None"]
    removed = house_discovery(VIEW, [("cam", "a", "Voiture")], False, **wanted)
    assert [m.topic for m in removed] == [m.topic for m in messages]
    assert {m.payload for m in removed} == {""}


def test_former_zone_name_and_reserved_names(tmp_path):
    camera = CameraConfig(id="cam", name="Cam", url="x", alert_zone=LOW)
    assert camera.property_zone == LOW
    with pytest.raises(ValueError, match="alert_zone"):
        CameraConfig(id="cam", name="Cam", url="x", alert_zone=LOW, property_zone=LOW)
    path = tmp_path / "c.yaml"
    path.write_text("mqtt: {host: h}\ncameras: [{id: house, name: H, url: x}]")
    with pytest.raises(ConfigError, match="réservé"):
        load_config(path)
    assert Category.PERSON == "person"

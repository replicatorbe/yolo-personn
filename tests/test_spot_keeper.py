import json

import numpy as np
import pytest
from helpers import FakeTransport, det
from test_controller import ListSource, OnePlate, ScriptedDetector

from yolo_personn.config import CameraConfig, Config, PlateAreaConfig, SpotConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category
from yolo_personn.models.parking import OTHER, UNIDENTIFIED, ParkedPlates, VehicleSightings
from yolo_personn.models.plates import Passage, PlateReading, Vehicle
from yolo_personn.models.repository import Repository
from yolo_personn.services.plate_area import PlateAreaCollector
from yolo_personn.services.spot_keeper import SpotKeeper
from yolo_personn.services.video import Frame
from yolo_personn.views.mqtt_messages import MqttView

USUAL, STRANGER, NEIGHBOUR = "1ABC234", "2DEF567", "1XYZ999"
grain = 110 + 25 * np.random.default_rng(2).normal(size=(180, 320, 1))
GRAVEL = (grain * [0.8, 1.0, 1.1]).clip(0, 255).astype(np.uint8)
CAR = np.full(GRAVEL.shape, (60, 80, 90), np.uint8)
SPOT = SpotConfig(id="a", name="Voiture", box=(0.1, 0.1, 0.3, 0.3), plate=USUAL)


class Story:
    """Une place, jouée seconde par seconde."""

    def __init__(self, repository=None, spot=SPOT, start=1000.0):
        self.repository = repository or Repository(":memory:")
        self.parked = ParkedPlates()
        self.parked.expect(NEIGHBOUR)
        self.road = VehicleSightings()
        self.keeper = SpotKeeper("cam", [spot], self.parked, self.repository, sightings=self.road)
        self.ts = start

    def show(self, image, seconds):
        for _ in range(seconds):
            self.keeper.update(image, self.ts)
            self.ts += 1
        return self

    def drive(self):
        self.road.saw("gate", self.ts)
        return self

    def read(self, plate):
        self.keeper.passage(Passage("cam", self.ts, plate, 0.95, 5))
        return self

    @property
    def label(self):
        return self.keeper.states[0].label

    @property
    def history(self):
        return [(c.name, c.occupied) for c in self.repository.spot_changes()]


def test_identity_comes_only_from_a_plate():
    assert Story().show(GRAVEL, 60).show(CAR, 60).label == UNIDENTIFIED
    assert Story().show(GRAVEL, 60).read(USUAL).show(CAR, 60).label == "Voiture"
    assert Story().show(GRAVEL, 60).read(STRANGER).show(CAR, 60).label == OTHER
    known = Story()
    known.repository.save_vehicle(Vehicle(STRANGER, "Livreur", "livreurs"))
    assert known.show(GRAVEL, 60).read(STRANGER).show(CAR, 60).label == "Livreur"


def test_irrelevant_plates_prove_nothing():
    assert Story().show(GRAVEL, 60).read(NEIGHBOUR).show(CAR, 60).label == UNIDENTIFIED
    assert Story().show(GRAVEL, 20).read(USUAL).show(GRAVEL, 400).show(CAR, 60).label == UNIDENTIFIED


def test_plate_seen_by_another_camera_identifies_only_the_usual_car():
    story = Story().show(GRAVEL, 60)
    story.parked.saw(USUAL, story.ts)
    assert story.show(CAR, 60).label == "Voiture"
    story = Story().show(GRAVEL, 60)
    story.parked.saw(STRANGER, story.ts)
    assert story.show(CAR, 60).label == UNIDENTIFIED


def test_plate_given_shortly_after_the_arrival_still_counts():
    story = Story().show(GRAVEL, 60).show(CAR, 25)
    assert story.label == UNIDENTIFIED
    assert story.read(USUAL).show(CAR, 5).label == "Voiture"
    assert story.history == [("Voiture", True)]
    late = Story().show(GRAVEL, 60).show(CAR, 200).read(USUAL).show(CAR, 5)
    assert late.label == UNIDENTIFIED  # la voiture habituelle passe : un inconnu est peut-être à sa place


def test_departure_gives_its_name_to_the_arrival_but_not_to_the_next_car():
    story = Story().show(GRAVEL, 60).show(CAR, 400).read(STRANGER).show(GRAVEL, 100)
    assert story.history == [(OTHER, True), (OTHER, False)]
    assert story.show(CAR, 60).label == UNIDENTIFIED
    story = Story().show(GRAVEL, 60).read(USUAL).show(CAR, 400).show(GRAVEL, 5).read(USUAL).show(GRAVEL, 100)
    assert story.show(CAR, 60).label == UNIDENTIFIED
    assert story.history == [("Voiture", True), ("Voiture", False), (UNIDENTIFIED, True)]


def test_usual_plate_stays_protected_while_nobody_else_is_known_to_be_there():
    assert USUAL in Story().show(GRAVEL, 60).show(CAR, 60).parked
    assert USUAL not in Story().show(GRAVEL, 60).read(STRANGER).show(CAR, 60).parked
    assert USUAL not in Story().show(GRAVEL, 60).parked


@pytest.mark.parametrize(("pause", "label"), [(60, "Voiture"), (3600, UNIDENTIFIED)])
def test_identity_survives_a_short_restart(pause, label):
    first = Story().show(GRAVEL, 60).read(USUAL).show(CAR, 200)
    again = Story(first.repository, start=first.ts + pause).show(CAR, 30)
    assert again.label == label
    assert len(again.history) == 1  # la reprise n'est pas une arrivée
    since = again.keeper.states[0].since
    assert since == (1060 if label == "Voiture" else None)


def test_car_arrived_during_the_restart_is_not_identified():
    first = Story().show(GRAVEL, 100)
    assert Story(first.repository, start=first.ts + 60).show(CAR, 30).label == UNIDENTIFIED


def test_spot_without_a_usual_plate_works_as_before():
    spot = SPOT.model_copy(update={"plate": ""})
    story = Story(spot=spot).show(GRAVEL, 60).show(CAR, 60)
    assert story.label == "Voiture" and story.history == [("Voiture", True)]
    assert not story.keeper.unidentified


class Daylight:
    """Plaque illisible, puis lisible."""

    def __init__(self, plate):
        self.plate, self.calls, self.visible = plate, 0, False

    def read(self, image):
        self.calls += 1
        return PlateReading(self.plate, (0.98,) * 7, 90) if self.visible else None


@pytest.mark.parametrize(("plate", "label"), [(USUAL, "Voiture"), (STRANGER, OTHER)])
def test_parked_car_is_identified_in_the_morning_without_a_passage(plate, label, caplog):
    caplog.set_level("INFO")
    reader, repository, transport = Daylight(plate), Repository(":memory:"), FakeTransport()
    config = CameraConfig(id="cam", name="Cam", url="x", spots=[SPOT], plates=True)
    area = PlateAreaCollector("cam", reader, 60, ["NLLLDDD"], PlateAreaConfig(box=(0.4, 0.4, 1, 1)))

    class Night(ListSource):
        def frames(self, fps):
            for frame in self._frames:
                reader.visible = frame.ts > 1600
                yield frame

    images = [GRAVEL] * 60 + [CAR] * 840
    frames = [Frame(image, 1000.0 + i) for i, image in enumerate(images)]
    CameraController(
        config, Night(frames), ScriptedDetector(), transport, MqttView("base"), repository, area
    ).run()
    sent = [json.loads(m.payload) for m in transport.messages if m.topic == "base/cam/spot/a"]
    assert [m["vehicle"] for m in sent] == [None, None, label]
    assert [(c.name, c.occupied) for c in repository.spot_changes()] == [(label, True)]
    assert repository.visits() == [] and reader.calls < 160
    assert plate not in caplog.text and all(plate not in m.payload for m in transport.messages)


def test_spot_message():
    def message(story):
        return json.loads(MqttView("b").spot("cam", "Cam", story.keeper.states[0]).payload)

    empty = Story().show(GRAVEL, 60)
    unknown, usual = message(Story().show(GRAVEL, 60).show(CAR, 60)), message(empty.read(USUAL).show(CAR, 60))
    other = message(Story().show(GRAVEL, 60).read(STRANGER).show(CAR, 60))
    fields = ("occupied", "vehicle", "usual", "visitor")
    assert [unknown[f] for f in fields] == [True, None, None, None]
    assert [usual[f] for f in fields] == [True, "Voiture", True, None]
    assert [other[f] for f in fields] == [True, OTHER, False, OTHER]


def test_plate_read_by_the_controller_reaches_the_spot():
    class Entrance(OnePlate):
        parked_tracks = frozenset()

        def update(self, image, tracks, ts):
            return [Passage("cam", ts, USUAL, 0.95, 5)] if ts == 1050 else []

        def close(self):
            return []

    repository = Repository(":memory:")
    frames = [Frame(image, 1000.0 + i) for i, image in enumerate([GRAVEL] * 60 + [CAR] * 40)]
    config = CameraConfig(id="cam", name="Cam", url="x", spots=[SPOT])
    controller = CameraController(
        config, ListSource(frames), ScriptedDetector(), FakeTransport(), MqttView("b"), repository, Entrance()
    )
    controller.run()
    assert controller.spots[0].label == "Voiture"


def test_each_arrival_and_departure_is_told_once_with_its_vehicle():
    story = Story()
    story.repository.save_vehicle(Vehicle(USUAL, "Maman", "famille"))
    story.repository.save_vehicle(Vehicle(STRANGER, "Livreur", "livreurs"))
    story.show(GRAVEL, 60).read(USUAL).show(CAR, 400).show(GRAVEL, 400).read(STRANGER).show(CAR, 400)
    told = [(m.arrived, m.vehicle, m.group, m.usual) for m in story.keeper.take_movements()]
    assert told == [
        (True, "Voiture", "famille", True),
        (False, "Voiture", "famille", True),
        (True, "Livreur", "livreurs", False),
    ]
    assert story.keeper.take_movements() == []


def test_the_state_at_start_is_not_an_arrival():
    assert Story().show(CAR, 60).keeper.take_movements() == []


def test_car_is_home_away_or_unknown():
    def car(story):
        return story.keeper.states[0].car

    assert car(Story().show(GRAVEL, 60)) == "away"
    assert car(Story().show(GRAVEL, 60).read(USUAL).show(CAR, 60)) == "home"
    assert car(Story().show(GRAVEL, 60).read(STRANGER).show(CAR, 60)) == "away"
    assert car(Story().show(GRAVEL, 60).show(CAR, 60)) == "unknown"


def test_departure_time_survives_a_short_restart():
    first = Story().show(GRAVEL, 60).read(USUAL).show(CAR, 200).show(GRAVEL, 200)
    again = Story(first.repository, start=first.ts + 60).show(GRAVEL, 30)
    assert again.keeper.states[0].since == first.keeper.states[0].since == 1260
    assert len(again.history) == 2 and again.keeper.take_movements() == []


def veil_comes(story):
    """Le soleil efface peu à peu le gravier, sans saut ; il en reste un dixième, comme sous une voiture."""
    for share in np.geomspace(1, 0.1, 40):
        story.show(hazy(share), 5)
    return story.show(hazy(0.1), 200)


def hazy(share):
    return (GRAVEL * share + CAR.astype(float) * (1 - share)).astype(np.uint8)


def test_a_return_through_the_veil_is_proved_by_the_plate():
    story = veil_comes(Story().show(GRAVEL, 60))
    assert not story.keeper.states[0].occupied
    read_at = story.ts
    state = story.read(USUAL).show(hazy(0.1), 30).keeper.states[0]
    assert (state.occupied, state.label, state.since) == (True, "Voiture", read_at)
    story = veil_comes(Story().show(GRAVEL, 60)).read(STRANGER).show(hazy(0.1), 60)
    assert not story.keeper.states[0].occupied


def test_the_plate_read_on_leaving_is_not_a_return():
    story = Story().read(USUAL).show(CAR, 60).show(GRAVEL, 20).read(USUAL)
    assert not veil_comes(story).keeper.states[0].occupied


def test_plate_given_once_the_car_is_judged_still_counts_if_read_on_arrival():
    story = Story().show(GRAVEL, 60).show(CAR, 125)
    story.keeper.passage(Passage("cam", story.ts - 124, USUAL, 0.95, 3))
    assert story.show(CAR, 2).label == "Voiture"
    assert story.history == [("Voiture", True)]


WATCHED = SPOT.model_copy(update={"seen_by": ["gate"]})
DROPS = CAR  # des gouttes lissent le gravier comme une carrosserie


def watched(**kwargs):
    return Story(spot=WATCHED, **kwargs)


def test_rain_on_the_lens_is_not_an_arrival():
    story = watched().show(GRAVEL, 60)
    for _ in range(5):
        story.show(DROPS, 300).show(GRAVEL, 30)
    assert story.history == [] and story.keeper.take_movements() == []


def test_a_car_seen_on_its_way_is_told_as_fast_as_before():
    story = watched().show(GRAVEL, 60).drive().show(GRAVEL, 25).show(CAR, 7)
    assert story.label == UNIDENTIFIED
    assert (
        watched().show(GRAVEL, 60).show(CAR, 2).drive().show(CAR, 5).label == UNIDENTIFIED
    )  # vue un peu après


def test_the_car_that_has_just_left_does_not_vouch_for_the_rain():
    story = watched().show(CAR, 60).show(GRAVEL, 40).drive().show(GRAVEL, 25).show(DROPS, 120)
    assert not story.keeper.states[0].occupied


def test_an_old_sighting_proves_nothing_but_the_plate_does():
    story = watched().show(GRAVEL, 60).drive().show(GRAVEL, 60).show(CAR, 100)
    assert not story.keeper.states[0].occupied
    assert story.read(USUAL).show(CAR, 10).label == "Voiture"


def test_rain_during_a_restart_is_not_an_arrival():
    first = watched().show(CAR, 60).show(GRAVEL, 60)
    again = Story(first.repository, WATCHED, first.ts + 30).show(DROPS, 300)
    assert not again.keeper.states[0].occupied
    assert again.keeper.states[0].since == first.keeper.states[0].since


@pytest.mark.parametrize(("zone", "told"), [([], True), ([[[0, 0], [0.01, 0], [0.01, 0.01]]], False)])
def test_cars_in_the_street_are_not_on_their_way(zone, told):
    road = VehicleSightings()
    frames = [Frame(GRAVEL, 1000.0 + i / 4) for i in range(20)]
    moving = [[det(Category.VEHICLE, x=40 + 12 * i)] for i in range(20)]

    class Passing(ScriptedDetector):
        def detect(self, image, *_):
            return moving.pop(0)

    CameraController(
        CameraConfig(id="gate", name="Gate", url="x", property_zone=zone), ListSource(frames), Passing(),
        FakeTransport(), MqttView("b"), Repository(":memory:"), sightings=road,
    ).run()  # fmt: skip
    assert (road.last(["gate"]) > 1000) is told


def test_an_unknown_camera_is_refused():
    camera = {"id": "cam", "name": "Cam", "url": "x"}
    spot = {"id": "a", "name": "A", "box": [0, 0, 0.1, 0.1], "seen_by": ["gate"]}
    with pytest.raises(ValueError, match="gate"):
        Config.model_validate({"mqtt": {"host": "h"}, "cameras": [{**camera, "spots": [spot]}]})

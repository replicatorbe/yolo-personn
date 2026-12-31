import numpy as np
from helpers import det

from yolo_personn.models.domain import Box, Category
from yolo_personn.models.parking import ParkedPlates
from yolo_personn.models.plates import PlateReading
from yolo_personn.services.plate_session import PlateCollector, _still
from yolo_personn.services.tracker import Track

IMAGE = np.zeros((400, 800, 3), np.uint8)
FORMATS = ["NLLLDDD"]


class FakeReader:
    def __init__(self, *texts, width=120):
        self.texts, self.width, self.shapes = list(texts), width, []

    def read(self, vehicle):
        self.shapes.append(vehicle.shape)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return PlateReading(text, (0.98,) * len(text), self.width) if text else None


def car(category=Category.VEHICLE, **box):
    track = Track(category, 0)
    track.add(det(category, **{"x": 100, "y": 100, "w": 300, "h": 200, **box}), 0, 120)
    return track


def feed(collector, track, n, start=0.0):
    return [p for i in range(n) for p in collector.update(IMAGE, [track], start + i * 0.25)]


def test_sure_plate_is_given_once_without_waiting_and_reading_stops():
    reader = FakeReader("1ABC234")
    collector = PlateCollector("cam", reader, 60, FORMATS)
    (passage,) = feed(collector, car(), 20)
    assert (passage.plate, passage.camera_id, passage.readings) == ("1ABC234", "cam", 5)
    assert len(reader.shapes) == 5
    assert collector.update(IMAGE, [], 100) == [] and collector.close() == []


def test_partial_plate_waits_for_departure():
    collector = PlateCollector("cam", FakeReader("1ABC234", "1ABC239", "1ABC234", "1ABC239"), 60, FORMATS)
    assert feed(collector, car(), 8) == []
    (passage,) = collector.update(IMAGE, [], 10)
    assert passage.plate == "1ABC23?" and not passage.complete and passage.seen_at == 1.75


def test_same_vehicle_tracked_twice_is_one_passage():
    collector = PlateCollector("cam", FakeReader("1ABC234"), 60, FORMATS)
    assert len(feed(collector, car(), 6)) == 1
    assert feed(collector, car(), 6, start=20) == []
    assert len(feed(collector, car(), 6, start=100)) == 1


def test_small_plates_and_other_categories_are_ignored():
    assert feed(PlateCollector("cam", FakeReader("1ABC234", width=30), 60, FORMATS), car(), 10) == []
    reader = FakeReader("1ABC234")
    collector = PlateCollector("cam", reader, 60, FORMATS)
    feed(collector, car(Category.ANIMAL), 10)
    feed(collector, car(w=40), 10)
    assert reader.shapes == []


def test_crop_stays_inside_the_image():
    reader = FakeReader("")
    feed(PlateCollector("cam", reader, 60, FORMATS), car(x=-20, y=300, w=900, h=300), 1)
    assert reader.shapes == [(115, 800, 3)]


class PlacedReader:
    """Plaque à une position donnée dans l'image, quel que soit le cadre du véhicule."""

    def __init__(self, positions):
        self.positions, self.track = iter(positions), None

    def read(self, vehicle):
        x, left, top = next(self.positions), max(0, self.track.box.x1 * 1.0), self.track.box.y1
        dx, dy = (self.track.box.x2 - left) * 0.05, (self.track.box.y2 - top) * 0.05
        ox, oy = max(0, int(left - dx)), int(top - dy)
        return PlateReading("1ABC234", (0.98,) * 7, 80, Box(x - ox, 150 - oy, x + 80 - ox, 170 - oy))


def drive(positions, step, parked=None):
    reader = PlacedReader(positions)
    collector, passages = PlateCollector("cam", reader, 60, FORMATS, parked), []
    track = reader.track = Track(Category.VEHICLE, 0)
    for i in range(len(positions)):
        track.add(det(Category.VEHICLE, x=100, y=100, w=300 + i * step, h=200), i * 0.25, 120)
        passages += collector.update(IMAGE, [track], i * 0.25)
    return passages + collector.close()


def test_plate_of_a_parked_car_behind_is_not_given_to_the_passing_car():
    assert drive([150] * 12, step=10) == []


def test_plate_of_a_moving_or_stopped_car_is_kept():
    assert len(drive([150 + i * 10 for i in range(12)], step=10)) == 1
    assert len(drive([150] * 12, step=0)) == 1


def test_plate_cut_by_the_edge_is_ignored():
    assert drive([0] * 12, step=0) == [] and drive([720] * 12, step=0) == []


def test_parked_car_is_a_passage_only_when_it_leaves():
    parked = ParkedPlates()
    parked.set("1-ABC-234", True)
    assert drive([150] * 12, 0, parked) == []
    assert len(drive([150] * 8 + [150 + i * 10 for i in range(12)], 0, parked)) == 1
    parked.set("1-ABC-234", False)
    assert len(drive([150] * 12, 0, parked)) == 1


def test_plate_uncovered_little_by_little_is_still():
    car = Box(0, 0, 300, 200)
    assert _still([(car, Box(x, 100, 180, 120)) for x in (130, 115, 100)])
    assert not _still([(car, Box(100 + d, 100, 180 + d, 120)) for d in (0, 15, 30)])
    assert not _still([(car, Box(100 - d, 100 - d, 180 + d, 120 + d)) for d in (0, 15, 30)])  # s'approche


def test_plate_given_late_keeps_the_time_it_was_read():
    collector, track = PlateCollector("cam", FakeReader(*["1ABC234"] * 3, ""), 60, FORMATS), car()
    assert feed(collector, track, 480) == []  # garé, encore suivi deux minutes
    (passage,) = collector.update(IMAGE, [], 130)
    assert passage.readings == 3 and passage.seen_at == 0.5


def test_stopped_vehicle_is_read_less_often_until_it_moves():
    reader = FakeReader("")
    collector = PlateCollector("cam", reader, 60, FORMATS)
    feed(collector, car(), 80)  # 20 s
    assert 25 <= len(reader.shapes) <= 31
    before, track = len(reader.shapes), Track(Category.VEHICLE, 0)
    for i in range(12):
        track.add(det(Category.VEHICLE, x=100 + 40 * i, y=100, w=300, h=200), 30 + i / 4, 120)
        collector.update(IMAGE, [track], 30 + i / 4)
    assert len(reader.shapes) == before + 12


def test_uncertain_plate_of_a_home_car_is_given_once_stopped():
    texts = ("1ABC234", "1ABC239") * 20
    parked = ParkedPlates()
    parked.expect("1ABC234")
    collector = PlateCollector("cam", FakeReader(*texts), 60, FORMATS, parked)
    assert feed(collector, car(), 8) == []  # peut-être encore en route
    (passage,) = feed(collector, car(), 16, start=2)
    assert passage.plate == "1ABC23?"
    stranger = PlateCollector("cam", FakeReader(*texts), 60, FORMATS, ParkedPlates())
    assert feed(stranger, car(), 40) == []

import numpy as np
from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.models.plates import PlateReading
from yolo_personn.services.plate_session import PlateCollector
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

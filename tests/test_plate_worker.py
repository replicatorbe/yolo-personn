import threading
import time

import numpy as np
from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.models.parking import ParkedPlates
from yolo_personn.models.plates import PlateReading
from yolo_personn.services.plate_session import PlateCollector
from yolo_personn.services.plate_worker import WAITING, PlateWorker
from yolo_personn.services.tracker import Track

IMAGE = np.zeros((400, 800, 3), np.uint8)


class SlowReader:
    """Attend le feu vert avant de rendre la plaque."""

    def __init__(self, error=False):
        self.go, self.calls, self.error = threading.Event(), 0, error

    def read(self, vehicle):
        self.go.wait(5)
        self.calls += 1
        if self.error and self.calls == 1:
            raise RuntimeError("boom")
        return PlateReading("1ABC234", (0.9,) * 7, 100)


def car(x=100):
    track = Track(Category.VEHICLE, 0.0)
    track.boxes.append(det(Category.VEHICLE, x=x, y=100, w=300, h=200).box)
    return track


def worker(reader):
    return PlateWorker(PlateCollector("cam", reader, 60, ["NLLLDDD"], ParkedPlates()))


def test_loop_never_waits_and_the_plate_comes_later():
    reader = SlowReader()
    plates, track = worker(reader), car()
    started = time.monotonic()
    assert all(plates.update(IMAGE, [track], i / 6) == [] for i in range(6))
    assert time.monotonic() - started < 1
    reader.go.set()
    (passage,) = plates.close()
    assert passage.plate == "1ABC234" and passage.track_id == track.id
    assert passage.seen_at == 4 / 6  # heure de l'image, pas de la fin de lecture


def test_finished_plate_is_given_once_by_a_later_update():
    reader = SlowReader()
    reader.go.set()
    plates, track, found = worker(reader), car(), []
    for i in range(300):
        found += plates.update(IMAGE, [track], i / 6)
        if found:
            break
        time.sleep(0.01)
    assert len(found) == 1 and plates.close() == []


def test_box_is_the_one_of_the_image_even_if_the_track_moved_on():
    boxes = []

    class Collector(PlateCollector):
        def update(self, image, tracks, ts):
            boxes.append(tracks[0].box.x1)
            return []

    plates, track = PlateWorker(Collector("cam", SlowReader(), 60, [])), car(100)
    plates.update(IMAGE, [track], 0)
    track.boxes.append(det(Category.VEHICLE, x=500, y=100, w=300, h=200).box)
    plates.close()
    assert boxes == [100]


def test_waiting_images_are_limited():
    reader = SlowReader()
    plates = worker(reader)
    for i in range(100):
        plates.update(IMAGE, [car()], i / 6)
    reader.go.set()
    plates.close()
    assert reader.calls <= WAITING + 1


def test_reading_error_does_not_stop_the_next_ones():
    reader = SlowReader(error=True)
    reader.go.set()
    plates, track = worker(reader), car()
    for i in range(7):
        plates.update(IMAGE, [track], i / 6)
    assert len(plates.close()) == 1


def test_close_without_any_image():
    assert worker(SlowReader()).close() == []

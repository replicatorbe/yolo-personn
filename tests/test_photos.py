from datetime import datetime

import numpy as np
from helpers import FakeTransport, det
from test_controller import ListSource

from yolo_personn.config import CameraConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category, Sighting
from yolo_personn.models.repository import Repository
from yolo_personn.services.photo_session import PhotoCollector
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.tracker import Track
from yolo_personn.services.video import Frame
from yolo_personn.views.mqtt_messages import MqttView

IMAGE = np.zeros((400, 800, 3), np.uint8)
CAR = Category.VEHICLE


def see(track, ts, **box):
    track.add(det(track.category, **box), ts, 120)
    return [track]


def test_best_whole_view_is_kept_once():
    collector, track = PhotoCollector("cam", [CAR]), Track(CAR, 0)
    collector.update(IMAGE, see(track, 0, x=0, y=100, w=390, h=200), 0)  # grand mais coupé par le bord
    collector.update(IMAGE, see(track, 1, x=300, y=100, w=300, h=200), 1)
    collector.update(IMAGE, see(track, 5, x=600, y=100, w=60, h=40), 5)
    collector.attach(track.id, "plate-id")
    assert collector.update(IMAGE, [], 10) == []
    ((sighting, image),) = collector.update(IMAGE, [], 11.5)
    assert (sighting.started_at, sighting.ended_at, sighting.passage_id) == (0, 5, "plate-id")
    assert image.shape == (300, 450, 3)
    assert collector.close() == []


def test_other_categories_are_not_photographed():
    collector = PhotoCollector("cam", [CAR])
    collector.update(IMAGE, see(Track(Category.PERSON, 0), 0), 0)
    assert collector.close() == []


def test_store_is_private_and_purge_leaves_nothing_old(tmp_path):
    store = PhotoStore(tmp_path / "photos")
    old, new = (datetime(2026, 1, d, 12).timestamp() for d in (1, 20))
    paths = [store.save(Sighting("c", CAR, "car", 0.9, ts, ts), IMAGE) for ts in (old, old, new)]
    assert store.path(paths[0]).stat().st_mode & 0o077 == 0
    store.purge(paths[:1], before=datetime(2026, 1, 10).timestamp())  # la 2e photo n'a pas de fiche
    left = {p.name for p in (tmp_path / "photos").rglob("*")}
    assert left == set(paths[2].split("/"))


class DrivingCar:
    def __init__(self):
        self.x = 0

    def detect(self, image, min_confidence):
        self.x += 40
        return [det(CAR, x=self.x, y=100, w=120, h=80)] if self.x < 600 else []


def test_controller_saves_one_photo_and_one_event(tmp_path):
    repository, store = Repository(":memory:"), PhotoStore(tmp_path)
    config = CameraConfig(id="cam", name="Cam", url="x", photos=["vehicle"])
    # une image toutes les 0,25 s, puis plus rien pendant 30 s
    frames = [Frame(IMAGE, 1000 + i * 0.25) for i in range(60)] + [Frame(IMAGE, 1045)]
    noise = np.random.default_rng(0)
    for frame in frames:
        frame.image = IMAGE.copy()
        frame.image[:20, :20] = noise.integers(0, 255)
    CameraController(
        config, ListSource(frames), DrivingCar(), FakeTransport(), MqttView("b"), repository, store=store
    ).run()
    (visit,) = repository.visits()
    assert visit.label == "vehicle" and store.path(repository.photo(visit.photo_id)).stat().st_size > 0
    assert len(repository.events()) == 1


def test_no_person_photo_when_it_turns_out_to_be_an_animal():
    collector, person = PhotoCollector("cam", [Category.PERSON]), Track(Category.PERSON, 0)
    for i in range(4):
        collector.update(IMAGE, see(person, i * 0.25, w=200, h=100), i * 0.25)
    animal = Track(Category.ANIMAL, 1)
    for i in range(4):
        ts = 1.5 + i * 0.25
        collector.update(IMAGE, [], ts, animals=see(animal, ts, x=100, w=200, h=100))
    assert collector.close() == []


def test_parked_car_has_no_photo_unless_it_leaves():
    collector, track = PhotoCollector("cam", [CAR]), Track(CAR, 0)
    collector.update(IMAGE, see(track, 0), 0)
    collector.hide(track.id)
    collector.attach(track.id, "plate-id")
    assert len(collector.close()) == 1
    collector.update(IMAGE, see(track, 1), 1)
    collector.hide(track.id)
    assert collector.close() == []


def test_flat_shape_a_few_pixels_above_the_bottom_is_not_a_person_photo():
    collector, track = PhotoCollector("cam", [Category.PERSON]), Track(Category.PERSON, 0)
    for i, gap in enumerate((0, 3, 1)):
        collector.update(IMAGE, see(track, i * 0.25, y=340 - gap, w=200, h=60), i * 0.25)
    assert collector.close() == []


def test_flat_shape_at_the_bottom_is_not_a_person_photo_unless_more_is_seen():
    for heights, photos in (([60, 70, 75], 0), ([60, 70, 300], 1), ([140, 145, 150], 1)):
        collector, track = PhotoCollector("cam", [Category.PERSON]), Track(Category.PERSON, 0)
        for i, h in enumerate(heights):
            collector.update(IMAGE, see(track, i * 0.25, y=400 - h, w=200, h=h), i * 0.25)
        assert len(collector.close()) == photos

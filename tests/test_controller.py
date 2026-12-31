import json
import sqlite3

import cv2
import numpy as np
from helpers import FakeTransport, det

from yolo_personn.app import App
from yolo_personn.config import CameraConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.alerts import AlertBook, AlertRule
from yolo_personn.models.domain import Category
from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.repository import Repository
from yolo_personn.services.motion import SIZE, MotionDetector
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.video import FileSource, Frame, LiveSource
from yolo_personn.views.mqtt_messages import MqttView

BLACK = np.zeros((576, 704, 3), np.uint8)


class ListSource:
    def __init__(self, frames):
        self._frames = frames

    def start(self): ...

    def stop(self): ...

    def frames(self, fps):
        yield from self._frames


class ScriptedDetector:
    """Rend les détections prévues pour l'instant de l'image (codé dans le premier pixel)."""

    def __init__(self, detections=(), error_at=None):
        self.detections, self.shapes, self.calls, self.error_at = list(detections), [], 0, error_at

    def detect(self, image, min_confidence):
        self.calls += 1
        self.shapes.append(image.shape)
        if self.calls == self.error_at:
            raise RuntimeError("boom")
        return self.detections


def make(frames, detector, **settings):
    transport = FakeTransport()
    config = CameraConfig(id="cam", name="Cam", url="x", **settings)
    controller = CameraController(
        config, ListSource(frames), detector, transport, MqttView("base"), Repository(":memory:")
    )
    return controller, transport


def still(n, step=0.25):
    return [Frame(BLACK, i * step) for i in range(n)]


def test_person_is_published_from_start_to_end():
    controller, transport = make(still(20), ScriptedDetector([det()]))
    controller.run()
    assert transport.on("person/state") == ["OFF", "ON", "OFF"]
    assert [json.loads(p)["type"] for p in transport.on("/event")] == ["start", "end"]
    assert transport.on("cam/status") == ["offline", "online"]


def test_still_scene_is_analysed_once_per_second():
    detector = ScriptedDetector()
    make(still(40), detector)[0].run()
    assert detector.calls == 10


def test_image_is_restored_to_its_real_ratio():
    detector = ScriptedDetector()
    make(still(1), detector, aspect="16:9")[0].run()
    assert detector.shapes == [(396, 704, 3)]


def test_threshold_category_and_zone_filters():
    weak, animal = det(conf=0.3), det(Category.ANIMAL)
    top = [[(0, 0), (1, 0), (1, 0.5), (0, 0.5)]]
    outside = det(x=100, y=50)
    for detections, settings in (
        ([weak], {}),
        ([animal], {"confidence": {"person": 0.4}}),
        ([outside], {"zones": {"exclude": top}}),
    ):
        controller, transport = make(still(20), ScriptedDetector(detections), **settings)
        controller.run()
        assert transport.on("/event") == []


def test_lost_stream_is_announced_and_an_error_does_not_stop_the_loop():
    frames = still(8) + [None] + [Frame(BLACK, 3 + i * 0.25) for i in range(8)]
    controller, transport = make(frames, ScriptedDetector([det()], error_at=1))
    controller.run()
    assert transport.on("cam/status") == ["offline", "online", "offline", "online"]
    assert "ON" in transport.on("person/state")


def luma(image):
    return Frame(image, 0).luma(SIZE)


def test_motion_and_scene_change():
    motion = MotionDetector()
    motion.update(luma(BLACK))
    assert not motion.update(luma(BLACK)).moving
    walker = BLACK.copy()
    walker[300:380, 300:330] = 200
    result = motion.update(luma(walker))
    assert result.moving and not result.scene_changed
    assert motion.update(luma(np.full_like(BLACK, 200))).scene_changed


def test_file_source_samples_at_requested_rate(tmp_path):
    path = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 64))
    for _ in range(40):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    stamps = [f.ts for f in FileSource(path, start_ts=0).frames(4)]
    assert len(stamps) == 8 and stamps[1] == 0.25


def test_unreachable_stream_reports_offline_without_leaking_the_url(caplog):
    source = LiveSource("cam", "rtsp://user:hunter2@127.0.0.1:9/x")
    source.start()
    assert next(source.frames(10)) is None
    source.stop()
    assert "indisponible" in caplog.text and "hunter2" not in caplog.text


class OnePlate:
    def reset_scene(self): ...

    def photo(self, passage): ...

    def update(self, image, tracks, ts):
        return []

    def close(self):
        return [Passage("cam", 1000, "1ABC23?", 0.95, 4)]


def test_plate_is_recorded_identified_published_and_never_logged(caplog):
    caplog.set_level("INFO")
    repository = Repository(":memory:")
    repository.save_vehicle(Vehicle("1ABC234", "Maman", "famille"))
    config = CameraConfig(id="cam", name="Cam", url="x", plates=True)
    for record in (False, True):
        transport = FakeTransport()
        CameraController(
            config,
            ListSource([]),
            ScriptedDetector(),
            transport,
            MqttView("base"),
            repository,
            OnePlate(),
            record=record,
        ).run()
        assert len(repository.visits()) == int(record)
    (message,) = [m for m in transport.messages if m.topic == "base/cam/plate"]
    body = json.loads(message.payload)
    assert not message.retain
    assert (body["plate"], body["complete"], body["name"]) == ("1ABC23?", False, "Maman")
    assert "plaque lue (connue)" in caplog.text and "1ABC" not in caplog.text


def test_turning_camera_is_not_confused_with_a_passing_object():
    noise = np.random.default_rng(1).integers(0, 255, (36, 44, 3), np.uint8)
    scene = cv2.resize(noise, (704, 576), interpolation=cv2.INTER_CUBIC)
    motion = MotionDetector()
    motion.update(luma(scene))
    assert motion.update(luma(np.roll(scene, 20, axis=1))).scene_changed

    motion = MotionDetector()
    for x in (50, 90, 130):
        image = scene.copy()
        image[200:450, x : x + 250] = scene[50:300, 300:550]
        assert not motion.update(luma(image)).scene_changed


def test_alert_is_sent_once_and_not_retained():
    rule = AlertRule("n", "N", frozenset({Category.PERSON}), frozenset(), 0, 0, 300)
    transport = FakeTransport()
    controller = CameraController(
        CameraConfig(id="cam", name="Cam", url="x"),
        ListSource(still(40)),
        ScriptedDetector([det()]),
        transport,
        MqttView("base"),
        Repository(":memory:"),
        alerts=AlertBook([rule]),
    )
    controller.run()
    (message,) = [m for m in transport.messages if m.topic == "base/alert"]
    assert not message.retain and json.loads(message.payload)["camera"] == "cam"


def test_plate_read_in_an_area_is_kept_with_its_photo(tmp_path):
    class AreaPlate(OnePlate):
        def photo(self, passage):
            return BLACK

    repository, store = Repository(":memory:"), PhotoStore(tmp_path)
    config = CameraConfig(id="cam", name="Cam", url="x")
    controller = CameraController(
        config, ListSource(still(4)), ScriptedDetector(), FakeTransport(), MqttView("b"), repository,
        AreaPlate(), store,
    )  # fmt: skip
    controller.run()
    (visit,) = repository.visits()
    assert visit.plate and store.path(repository.photo(visit.photo_id)).is_file()


HOUSE = [[(0, 0.6), (1, 0.6), (1, 1), (0, 1)]]


def alerts_for(steps, zone):
    """`steps` : détections de chaque image."""

    class Steps(ScriptedDetector):
        def detect(self, image, min_confidence):
            self.detections = steps[min(self.calls, len(steps) - 1)]
            return super().detect(image, min_confidence)

    rule = AlertRule("n", "N", frozenset({Category.PERSON}), frozenset(), 0, 0, 0)
    transport = FakeTransport()
    noise = np.random.default_rng(1)
    frames = [Frame(noise.integers(0, 255, BLACK.shape, np.uint8), i * 0.25) for i in range(len(steps))]
    config = CameraConfig(id="cam", name="Cam", url="x", alert_zone=zone)
    controller = CameraController(
        config, ListSource(frames), Steps(), transport, MqttView("base"), Repository(":memory:"),
        alerts=AlertBook([rule]),
    )  # fmt: skip
    controller.run()
    topics = [m.topic for m in transport.messages]
    return topics.count("base/alert"), topics.count("base/cam/event")


def test_alert_only_when_someone_enters_the_zone():
    street = [det(x=20 + 5 * i, y=50, h=200, conf=0.8) for i in range(24)]  # pieds à 0,43
    house = det(x=500, y=250, h=200, conf=0.8)  # pieds à 0,78
    passing = [[p] for p in street]
    assert alerts_for(passing, HOUSE) == (0, 2)  # présence publiée, sans alerte
    assert alerts_for(passing, [])[0] == 1
    entering = [[p] if i < 12 else [p, house] for i, p in enumerate(street)]
    assert alerts_for(entering, HOUSE)[0] == 1


def test_end_is_announced_even_when_nothing_can_be_saved(tmp_path):
    class Full(PhotoStore):
        def save(self, sighting, image):
            raise OSError("disque plein")

    repository, transport = Repository(":memory:"), FakeTransport()
    config = CameraConfig(id="cam", name="Cam", url="x", photos=["person"])
    detector = ScriptedDetector([det()])
    controller = CameraController(
        config, ListSource(still(20)), detector, transport, MqttView("base"), repository, store=Full(tmp_path)
    )
    repository._db.execute("PRAGMA query_only = ON")
    controller.run()
    assert transport.on("person/state") == ["OFF", "ON", "OFF"]


def test_housekeeping_failure_does_not_stop_the_application(caplog):
    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")

    app = App.__new__(App)
    app._purge, app._count_traffic = full, full
    app._tidy()
    assert caplog.text.count("entretien impossible") == 2

import numpy as np
import pytest
from helpers import FakeTransport, det
from test_controller import ListSource, ScriptedDetector, still

from yolo_personn.config import CameraConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category
from yolo_personn.models.repository import Repository
from yolo_personn.services.animal_check import ModelCheck
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.views.mqtt_messages import MqttView

DOG = det(Category.ANIMAL, conf=0.6, label="dog")


@pytest.mark.parametrize(
    ("found", "label"),
    [
        ([DOG], "dog"),
        ([DOG, det(conf=0.15)], None),  # une personne est peut-être là aussi
        ([det(Category.ANIMAL, conf=0.2, label="dog")], None),
        ([], None),
    ],
)
def test_only_a_clear_animal_changes_the_label(found, label):
    assert ModelCheck(ScriptedDetector(found)).label(np.zeros((9, 9, 3), np.uint8)) == label


@pytest.mark.parametrize("asked", [True, False])
def test_photo_is_kept_as_an_animal_and_the_presence_is_unchanged(tmp_path, asked):
    repository, transport = Repository(":memory:"), FakeTransport()
    config = CameraConfig(id="cam", name="Cam", url="x", photos=["person"], check_animals=asked)
    CameraController(
        config, ListSource(still(20)), ScriptedDetector([det(conf=0.8)]), transport, MqttView("base"),
        repository, store=PhotoStore(tmp_path), animal_check=ModelCheck(ScriptedDetector([DOG])),
    ).run()  # fmt: skip
    (visit,) = repository.visits()
    assert visit.label == ("dog" if asked else "person") and visit.photo_id
    assert [e.category for e in repository.events()] == [Category.PERSON]

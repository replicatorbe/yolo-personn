import os
import subprocess
import sys

from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.services.detector import LABELS, YoloDetector, merge_duplicates, openvino_model
from yolo_personn.views.labels import label_fr

CAR = Category.VEHICLE


def test_same_vehicle_seen_as_car_and_truck_is_one():
    car, truck = det(CAR, w=300, conf=0.8, label="car"), det(CAR, x=104, w=300, conf=0.5, label="truck")
    assert merge_duplicates([truck, car]) == [car]


def test_neighbours_and_other_categories_are_kept():
    group = [det(CAR, x=100, w=200), det(CAR, x=200, w=200), det(Category.PERSON, x=100, w=200)]
    assert len(merge_duplicates(group)) == 3


def test_species_is_not_kept_but_vehicles_stay_precise():
    assert {label for category, label in LABELS.values() if category is Category.ANIMAL} == {"animal"}
    assert LABELS["truck"] == (CAR, "truck")
    assert (label_fr("cat"), label_fr("cow"), label_fr("truck")) == ("animal", "animal", "camion")


def test_openvino_model_is_prepared_again_only_when_the_model_changes(tmp_path, monkeypatch):
    model, exports = tmp_path / "m.pt", []
    model.write_bytes(b"")

    class Yolo:
        def __init__(self, path):
            self.path = path

        def export(self, **options):
            exports.append(self.path)
            (tmp_path / "m_openvino_model").mkdir(exist_ok=True)
            (tmp_path / "m_openvino_model" / "m.xml").write_text("")

    monkeypatch.setitem(sys.modules, "openvino_telemetry", None)
    monkeypatch.setattr("ultralytics.YOLO", Yolo)
    assert openvino_model(model) == openvino_model(model) == tmp_path / "m_openvino_model"
    assert len(exports) == 1
    later = model.stat().st_mtime + 60
    os.utime(model, (later, later))
    openvino_model(model)
    assert len(exports) == 2


def test_openvino_crash_falls_back_to_pytorch(monkeypatch, caplog):
    class Yolo:
        names = {0: "person"}

        def __init__(self, path, task=None):
            assert path == "models/m.pt"

    def crash(command, **options):
        raise subprocess.CalledProcessError(-11, command)

    monkeypatch.setattr("ultralytics.YOLO", Yolo)
    monkeypatch.setattr("yolo_personn.services.detector.find_spec", lambda name: True)
    monkeypatch.setattr("yolo_personn.services.detector.subprocess.run", crash)
    with caplog.at_level("INFO"):
        YoloDetector("models/m.pt", "cpu")
    assert "PyTorch prend le relais" in caplog.text and "chargé sur cpu" in caplog.text

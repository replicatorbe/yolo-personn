import stat

from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.repository import PlateRepository, identify

MUM = Vehicle("1ABC234", "Maman", "famille")
POST = Vehicle("1ABC239", "Facteur", "livreurs")


def test_vehicles_are_saved_replaced_and_removed(tmp_path):
    path = tmp_path / "sub" / "plates.db"
    repo = PlateRepository(path)
    repo.save_vehicle(MUM)
    repo.save_vehicle(Vehicle("1ABC234", "Papa", "famille"))
    repo.close()
    repo = PlateRepository(path)
    assert [v.name for v in repo.vehicles()] == ["Papa"]
    assert repo.remove_vehicle("1ABC234") and not repo.remove_vehicle("1ABC234")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_identify():
    known = [MUM, POST]
    assert identify("1ABC234", known) == MUM
    assert identify("1A?C234", known) == MUM
    assert identify("1ABC23?", known) is None
    assert identify("2XYZ000", known) is None


def test_search_and_purge():
    repo = PlateRepository(":memory:")
    for i, (camera, plate) in enumerate([("a", "1ABC234"), ("b", "2XYZ567"), ("a", "2X?Z567")]):
        repo.add_passage(Passage(camera, 100.0 + i, plate, 0.9, 5))
    assert [p.seen_at for p in repo.passages()] == [100, 101, 102]
    assert [p.plate for p in repo.passages(since=101, until=102)] == ["2XYZ567"]
    assert [p.camera_id for p in repo.passages(plate="XYZ")] == ["b", "a"]
    assert len(repo.passages(camera_id="a", plate="ABC")) == 1
    assert repo.purge(before=102) == 2 and len(repo.passages()) == 1

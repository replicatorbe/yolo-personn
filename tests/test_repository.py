import sqlite3
import stat

import pytest

from yolo_personn.models.domain import Category, PresenceEvent, Sighting
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.parking import SpotChange
from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.repository import Repository, identify

MUM = Vehicle("1ABC234", "Maman", "famille")
POST = Vehicle("1ABC239", "Facteur", "livreurs")


def test_vehicles_are_saved_replaced_and_removed(tmp_path):
    path = tmp_path / "sub" / "plates.db"
    repo = Repository(path)
    repo.save_vehicle(MUM)
    repo.save_vehicle(Vehicle("1ABC234", "Papa", "famille"))
    repo.close()
    repo = Repository(path)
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
    repo = Repository(":memory:")
    for i, (camera, plate) in enumerate([("a", "1ABC234"), ("b", "2XYZ567"), ("a", "2X?Z567")]):
        repo.add_passage(Passage(camera, 100.0 + i, plate, 0.9, 5))
    assert [v.at for v in repo.visits()] == [100, 101, 102]
    assert [v.at for v in repo.visits(newest_first=True, limit=2)] == [102, 101]
    assert [v.plate for v in repo.visits(since=101, until=102)] == ["2XYZ567"]
    assert [v.camera_id for v in repo.visits(plate="XYZ")] == ["b", "a"]
    assert len(repo.visits(camera_id="a", plate="ABC")) == 1
    repo.save_vehicle(MUM)
    assert [v.at for v in repo.visits(unknown=True, limit=1, offset=1)] == [102]
    assert repo.purge_passages(before=102) == 2 and len(repo.visits()) == 1


def test_photo_and_plate_of_one_visit_make_one_line():
    repo = Repository(":memory:")
    repo.save_vehicle(MUM)
    passage = Passage("a", 105, "1ABC234", 0.9, 5)
    repo.add_passage(passage)
    linked = Sighting("a", Category.VEHICLE, "car", 0.9, 100, 106, "d/x.jpg", passage.id)
    repo.add_sighting(linked)
    repo.add_sighting(Sighting("b", Category.VEHICLE, "truck", 0.9, 200, 201, "d/y.jpg"))
    first, second = repo.visits()
    assert (first.at, first.label, first.photo_id, first.vehicle) == (100, "car", linked.id, MUM)
    assert (second.plate, second.vehicle) == (None, None)
    assert [v.at for v in repo.visits(plate="ABC")] == [100]  # la photo sans plaque ne gêne pas la recherche
    assert repo.photo(linked.id) == "d/x.jpg" and repo.photo("nope") is None
    assert repo.expired_photos(150) == ["d/x.jpg"]
    repo.purge_history(150)
    assert [(v.plate, v.photo_id) for v in repo.visits()][0] == ("1ABC234", None)  # la plaque reste


def test_events_and_zones():
    repo = Repository(":memory:")
    for i, category in enumerate((Category.PERSON, Category.ANIMAL)):
        repo.add_event(PresenceEvent("a", category, "x", 0.9, i, i + 1, i + 1))
    assert [e.category for e in repo.events()] == [Category.ANIMAL, Category.PERSON]
    assert len(repo.events(category="person")) == 1 and repo.events(camera_id="b") == []
    assert repo.zones("a") is None
    repo.save_zones("a", ZoneFilter([], [[(0, 0), (1, 0), (1, 0.5)]]))
    assert not repo.zones("a").accepts((0.9, 0.2)) and repo.zones("a").accepts((0.5, 0.9))


def test_visits_by_category():
    repo = Repository(":memory:")
    repo.add_sighting(Sighting("a", Category.PERSON, "person", 0.9, 100, 101))
    repo.add_sighting(Sighting("a", Category.VEHICLE, "car", 0.9, 200, 201))
    repo.add_passage(Passage("a", 300, "1ABC234", 0.9, 5))
    assert [v.at for v in repo.visits(category="person")] == [100]
    assert [v.at for v in repo.visits(category="vehicle")] == [200, 300]
    assert [v.at for v in repo.visits(unknown=True)] == [200, 300]  # une personne n'a pas de plaque


def test_spot_changes_are_filtered_and_purged():
    repo = Repository(":memory:")
    changes = [SpotChange("a", "P", True, 100), SpotChange("b", "Q", False, 200)]
    for change in changes:
        repo.add_spot_change(change)
    assert repo.spot_changes() == changes
    assert repo.spot_changes(since=150) == repo.spot_changes(camera_id="b") == changes[1:]
    assert repo.purge_history(before=150) == 1 and repo.spot_changes() == changes[1:]


def test_full_disk_loses_history_but_never_stops_the_watch(caplog):
    repository = Repository(":memory:")
    repository._db.execute("PRAGMA query_only = ON")
    for _ in range(3):
        repository.add_spot_change(SpotChange("cam", "Voiture", True, 1.0))
    assert caplog.text.count("historique non enregistré") == 1
    with pytest.raises(sqlite3.Error):  # demandé par quelqu'un : il doit le savoir
        repository.save_vehicle(Vehicle("1ABC234", "Voiture"))
    repository._db.execute("PRAGMA query_only = OFF")
    repository.add_spot_change(SpotChange("cam", "Voiture", True, 1.0))
    assert len(repository.spot_changes()) == 1

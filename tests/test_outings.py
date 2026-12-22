from yolo_personn.models.outings import group
from yolo_personn.models.parking import SpotChange
from yolo_personn.models.plates import Vehicle
from yolo_personn.models.repository import Visit


def visit(at, label="person", camera="a", until=None, vehicle=None, photo=True):
    return Visit(at, camera, label, f"p{at}" if photo else None, None, None, until or at, vehicle)


def test_people_on_several_cameras_and_the_departure_are_one_outing():
    known = Vehicle("1ABC234", "Maman")
    visits = [visit(100), visit(130, camera="b"), visit(110, "car", until=230, vehicle=known)]
    (outing,) = group(visits, [SpotChange("a", "Place", False, 340)])
    assert (outing.start, outing.end, outing.photos, outing.cameras) == (100, 340, 3, 2)
    assert outing.vehicles == ["Maman"] and outing.changes[0].name == "Place"
    assert outing.cover.at == 100


def test_unknown_cars_stay_apart_and_do_not_extend_an_outing():
    street = [visit(at, "car") for at in (150, 220, 290)]
    outings = group([visit(100), *street, visit(360)])
    assert [o.start for o in outings] == [360, 290, 220, 150, 100]


def test_change_without_photo_is_shown():
    (outing,) = group([], [SpotChange("a", "Place", True, 50)])
    assert outing.cover is None and outing.photos == 0

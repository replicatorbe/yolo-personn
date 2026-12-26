from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.services.detector import LABELS, merge_duplicates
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

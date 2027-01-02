import numpy as np
import pytest
from helpers import det
from test_parking import BOX, CAR, GRAVEL, scene

from yolo_personn.config import SpotConfig
from yolo_personn.models.domain import Box, Category, Detection
from yolo_personn.services.car_check import CarCheck
from yolo_personn.services.parking import SpotWatcher

OVER = Box(0, 0, 200, 170)  # couvre la place
BESIDE = Box(150, 0, 320, 180)


def car(box=OVER, confidence=0.9, label="car"):
    return Detection(Category.VEHICLE, label, confidence, box)


class Precise:
    def __init__(self, *found):
        self.found, self.asked = list(found), 0

    def detect(self, image):
        self.asked += 1
        if self.found == ["panne"]:
            raise RuntimeError
        return self.found


class Film:
    def __init__(self, model, check_car=True):
        spot = SpotConfig(id="a", name="A", box=BOX, check_car=check_car)
        self.watcher, self.ts, self.changes = SpotWatcher(spot, CarCheck(model)), 0.0, []

    def show(self, image, seconds):
        for _ in range(seconds):
            if state := self.watcher.update(image, self.ts):
                self.changes.append(state.occupied)
            self.ts += 1
        return self.changes


def test_a_wet_car_has_not_left():
    model = Precise(car())
    film = Film(model)
    film.show(CAR, 60)
    assert film.show(scene(9), 1800) == [True]
    assert model.asked <= 15  # modèle lent : seulement au moment de conclure
    assert film.show(CAR, 60) == [True]
    model.found = []
    assert film.show(GRAVEL, 20) == [True, False]  # un vrai départ reste rapide


def test_without_the_option_nothing_changes():
    model = Precise(car())
    film = Film(model, check_car=False)
    film.show(CAR, 60)
    assert film.show(scene(9), 400) == [True, False]
    assert model.asked == 0


def test_a_wet_car_is_present_at_startup():
    assert Film(Precise(car())).show(scene(9), 60) == [True]
    assert Film(Precise()).show(GRAVEL, 60) == [False]


def test_a_departure_held_back_is_told_once_the_car_is_gone():
    model = Precise(car())
    film = Film(model)
    film.show(CAR, 60)
    film.show(GRAVEL, 20)  # la voiture manœuvre encore au-dessus de la place
    model.found = []
    assert film.show(GRAVEL, 20) == [True, False]


@pytest.mark.parametrize(
    "found",
    [car(BESIDE), car(confidence=0.4), car(label="bicycle"), det(Category.PERSON), "panne"],
)
def test_only_a_clear_car_over_the_spot_counts(found):
    assert not CarCheck(Precise(found)).covers(np.zeros((180, 320, 3), np.uint8), BOX)

import numpy as np

from yolo_personn.config import PlateAreaConfig
from yolo_personn.models.parking import ParkedPlates
from yolo_personn.models.plates import PlateReading
from yolo_personn.services.plate_area import PlateAreaCollector

EMPTY = np.full((200, 400, 3), 120, np.uint8)
PARKED = EMPTY.copy()
PARKED[:, :100] = 20


class CarReader:
    """Ne lit une plaque que si la voiture (sombre) est là."""

    def __init__(self, readable=True):
        self.readable, self.shapes = readable, []

    def read(self, image):
        self.shapes.append(image.shape)
        visible = self.readable and image.mean() < 60
        return PlateReading("1ABC234", (0.98,) * 7, 90) if visible else None


def make(reader, parked=None, **area):
    config = PlateAreaConfig(box=(0, 0, 0.25, 1), **area)
    return PlateAreaCollector("cam", reader, 60, ["NLLLDDD"], config, parked)


class Film:
    def __init__(self, collector):
        self.collector, self.ts, self.passages = collector, 0.0, []

    def show(self, image, seconds):
        for _ in range(int(seconds * 2)):
            self.passages += self.collector.update(image, [], self.ts)
            self.ts += 0.5
        return len(self.passages)


def test_arrival_gives_one_passage_dated_at_arrival():
    film = Film(make(CarReader()))
    assert film.show(EMPTY, 10) == 0
    assert film.show(PARKED, 300) == 1
    assert (film.passages[0].plate, film.passages[0].seen_at) == ("1ABC234", 10)
    assert film.show(EMPTY, 60) == 1  # le départ ne se lit pas
    assert film.show(PARKED, 60) == 2


def test_car_already_there_at_start_is_ignored():
    assert Film(make(CarReader())).show(PARKED, 60) == 0


def test_someone_walking_in_front_of_a_parked_car_is_ignored():
    film = Film(make(CarReader()))
    film.show(PARKED, 10)
    walker = PARKED.copy()
    walker[:, 30:80] = 220
    film.show(walker, 1)
    assert film.show(PARKED, 60) == 0


def test_light_switching_is_not_an_arrival():
    film = Film(make(CarReader()))
    film.show(PARKED, 10)
    film.collector.reset_scene()
    assert film.show(np.clip(PARKED.astype(int) + 30, 0, 255).astype(np.uint8), 60) == 0


def test_arrival_at_night_is_not_reported_in_the_morning():
    reader = CarReader(readable=False)
    film = Film(make(reader))
    film.show(EMPTY, 10)
    film.show(PARKED, 120)
    attempts, reader.readable = len(reader.shapes), True
    assert film.show(PARKED, 600) == 0 and len(reader.shapes) == attempts


def test_image_is_straightened_before_reading():
    reader = CarReader()
    film = Film(make(reader, rotate=90, squeeze=0.6))
    film.show(EMPTY, 5)
    film.show(PARKED, 10)
    assert reader.shapes[0] == (100, 120, 3)


def test_photo_of_the_area_is_upright_and_given_once():
    film = Film(make(CarReader(), rotate=90, squeeze=0.6))
    film.show(EMPTY, 5)
    film.show(PARKED, 10)
    (passage,) = film.passages
    assert film.collector.photo(passage).shape == (100, 200, 3)
    assert film.collector.photo(passage) is None


def test_headlights_of_the_parked_car_are_not_an_arrival():
    parked = ParkedPlates()
    parked.set("1ABC234", True)
    film = Film(make(CarReader(), parked))
    film.show(PARKED, 10)
    lights = PARKED.copy()
    lights[:80, :80] = 90
    assert film.show(lights, 60) == 0
    assert Film(make(CarReader())).show(PARKED, 10) == 0


def test_arrival_is_a_passage_even_if_the_spot_is_confirmed_before_the_reading():
    parked, reader = ParkedPlates(), CarReader(readable=False)
    film = Film(make(reader, parked))
    film.show(EMPTY, 10)
    film.show(PARKED, 20)
    parked.set("1ABC234", True)
    reader.readable = True
    assert film.show(PARKED, 30) == 1


def test_plate_can_be_searched_in_a_tighter_frame_than_the_watched_area():
    reader = CarReader()
    film = Film(make(reader, read_box=(0.05, 0.1, 0.2, 0.9)))
    film.show(EMPTY, 10)
    assert film.show(PARKED, 60) == 1
    assert set(reader.shapes) == {(160, 60, 3)}
    assert film.collector.photo(film.passages[0]).shape == (200, 100, 3)  # la photo montre toute la zone

import json

import numpy as np

from yolo_personn.config import SpotConfig
from yolo_personn.services.parking import SpotWatcher, is_infrared, texture
from yolo_personn.views.mqtt_messages import MqttView

NOISE = np.random.default_rng(1).normal(0, 1, (180, 320))
WARM = np.array([0.8, 1.0, 1.2])


def scene(grain, light=100.0, colour=True):
    grey = light + NOISE * grain
    return np.clip(grey[..., None] * (WARM if colour else np.ones(3)), 0, 255).astype(np.uint8)


GRAVEL, CAR = scene(15), scene(1)
BOX = (0.1, 0.4, 0.3, 0.7)


class Film:
    def __init__(self, **config):
        self.watcher = SpotWatcher(SpotConfig(id="a", name="A", box=BOX, **config))
        self.ts, self.changes = 0.0, []

    def show(self, image, seconds):
        for _ in range(seconds):
            state = self.watcher.update(image, self.ts)
            if state is not None:
                self.changes.append((state.occupied, state.since))
            self.ts += 1
        return self.changes


def test_arrival_and_departure_change_the_state_once():
    film = Film()
    assert film.show(GRAVEL, 60) == [(False, None)]  # au démarrage : heure inconnue
    assert film.show(CAR, 60)[1:] == [(True, 60)]
    assert film.show(GRAVEL, 60)[2:] == [(False, 120)]


def test_brief_or_doubtful_images_change_nothing():
    film = Film()
    film.show(CAR, 60)
    film.show(GRAVEL, 10)  # un piéton, des phares
    film.show(CAR, 5)
    film.show(GRAVEL, 10)
    value = texture(scene(5), BOX)
    film.watcher._config.threshold = value * 1.05
    film.show(scene(5), 60)
    assert len(film.changes) == 1


def test_glare_is_not_an_arrival_but_a_lasting_state_is_accepted():
    film = Film()
    film.show(GRAVEL, 30)
    for grain in range(14, 0, -1):
        film.show(scene(grain), 5)  # le soleil voile peu à peu l'objectif
    assert film.show(scene(1), 3000) == [(False, None)]
    assert [occupied for occupied, _ in film.show(scene(1), 4500)] == [False, True]


GROUND = (0.6, 0.4, 0.8, 0.7)


def veiled(place, ground=8.0, light=160.0):
    """Image voilée : claire et peu contrastée ; `place` et `ground` sont les grains."""
    image = scene(ground, light)
    image[:, :160] = scene(place, light)[:, :160]
    return image


def test_a_departure_is_seen_through_the_veil():
    assert texture(veiled(6), BOX) < 0.05  # sous le seuil : la place vide ressemble à une voiture
    film = Film(ground=GROUND)
    film.show(veiled(1), 60)
    assert film.show(veiled(6), 60)[1:] == [(False, 60)]
    assert film.show(veiled(3, ground=4), 600)[2:] == []  # le voile s'épaissit
    assert Film().show(veiled(6), 60) == [(True, None)]
    assert Film(ground=GROUND).show(veiled(6), 60) == [(False, None)]


def test_the_veil_alone_moves_no_car():
    film = Film(ground=GROUND)
    film.show(scene(1), 30)
    for ground in (12, 8, 4, 2, 1, 4, 8):
        film.show(veiled(1, ground), 60)
    film.show(veiled(2), 60)  # doute
    film.show(veiled(1), 5)
    film.show(veiled(6), 10)  # un piéton
    film.show(veiled(1), 60)
    assert film.changes == [(True, None)]


def test_a_dark_or_unreadable_ground_changes_nothing():
    for image in (veiled(2, 3, light=60), veiled(1, 1.2)):
        assert Film(ground=GROUND).show(image, 60) == Film().show(image, 60) == [(True, None)]


def test_change_during_a_lost_stream_is_accepted():
    film = Film()
    film.show(GRAVEL, 200)
    film.ts += 600
    assert [occupied for occupied, _ in film.show(CAR, 30)] == [False, True]


def test_infrared_has_its_own_threshold():
    grey = scene(4, colour=False)
    assert is_infrared(grey) and not is_infrared(GRAVEL)
    assert Film().show(grey, 30) == [(True, None)]
    assert Film(infrared_threshold=0.01).show(grey, 30) == [(False, None)]


def test_a_slow_departure_is_admitted_sooner_than_a_slow_arrival():
    film = Film()
    film.show(scene(3), 60)  # voiture sous le voile
    assert texture(scene(8), BOX) < 6.5 * texture(scene(3), BOX)  # trop peu pour un saut
    assert film.show(scene(8), 290) == [(True, None)]
    assert film.show(scene(8), 30)[1:] == [(False, 60)]
    assert film.show(scene(3), 3000)[2:] == []


def test_a_parked_car_does_not_leave_at_dawn():
    parked, dawn = (scene(g, light=60, colour=False) for g in (3, 5))
    threshold = (texture(parked, BOX) * texture(dawn, BOX)) ** 0.5
    film = Film(infrared_threshold=threshold)
    film.show(parked, 60)
    for grain in (3.5, 4, 4.5):
        film.show(scene(grain, light=60, colour=False), 60)
    assert film.show(dawn, 1200) == [(True, None)]  # le jour se lève, l'image est encore en noir et blanc
    assert film.show(scene(8), 200) == [(True, None)]  # l'attente de la nuit ne compte pas
    assert [occupied for occupied, _ in film.show(scene(8), 200)] == [True, False]


def test_the_night_may_use_another_box():
    smooth, night = (0.6, 0.4, 0.8, 0.7), scene(15, light=60, colour=False)
    night[:, 160:] = 60  # lisse à droite, gravier à gauche
    settings = {"infrared_threshold": 0.03}
    assert Film(**settings).show(night, 30) == [(False, None)]
    assert Film(**settings, infrared_box=smooth).show(night, 30) == [(True, None)]
    assert Film(**settings, infrared_box=smooth).show(GRAVEL, 30) == [(False, None)]


def test_spot_message_is_retained_and_matches_discovery():
    film = Film()
    film.show(CAR, 30)
    view = MqttView("base")
    message = view.spot("cam", "Cam", film.watcher.state)
    body = json.loads(message.payload)
    assert message.retain and body["occupied"] is True and body["since"] is None
    config = json.loads(view.spot_discovery("cam", "Cam", "a", "A", True).payload)
    assert config["state_topic"] == message.topic


def test_arrival_at_night_is_seen_at_once_even_with_little_contrast():
    empty, parked = (scene(g, light=30, colour=False) for g in (3, 1))
    threshold = (texture(empty, BOX) * texture(parked, BOX)) ** 0.5
    film = Film(infrared_threshold=threshold)
    film.show(empty, 60)
    assert film.show(parked, 30)[1:] == [(True, 60)]


def test_arrival_is_told_after_five_seconds_departure_after_fifteen():
    film = Film()
    film.show(GRAVEL, 60)
    assert len(film.show(CAR, 5)) == 1 and len(film.show(CAR, 2)) == 2
    assert len(film.show(GRAVEL, 14)) == 2 and len(film.show(GRAVEL, 3)) == 3

import numpy as np
import pytest
from helpers import FakeTransport, det
from test_controller import ListSource, ScriptedDetector, still

from yolo_personn.config import CameraConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.alerts import AlertBook, AlertRule
from yolo_personn.models.domain import Category
from yolo_personn.models.repository import Repository
from yolo_personn.services.animal_check import ModelCheck, PersonFilter
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.tracker import Tracker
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


COLOUR = np.zeros((90, 160, 3), np.uint8)
COLOUR[..., 0] = 200


class Opinions:
    """Second avis dicté par le test, et compté."""

    def __init__(self):
        self.found, self.asked = [], 0

    def detect(self, image):
        self.asked += 1
        return self.found


def watch(opinions, image=COLOUR, confirm=False, score=0.1):
    tracker, people = Tracker(), PersonFilter(opinions, confirm, score)

    def show(ts, x):
        """Quelqu'un marche ; rend vrai s'il est annoncé."""
        opinions.found = [det(d.category, x=x, conf=d.confidence) for d in opinions.found]
        return bool(people.keep(image, tracker.update([det(x=x, conf=0.7)], ts), ts))

    return show


def test_a_clear_animal_is_not_announced_until_a_clear_person_is_seen():
    opinions = Opinions()
    show = watch(opinions)
    opinions.found = [det(Category.ANIMAL, conf=0.7)]
    assert not any(show(100 + i / 4, 10 + i) for i in range(12))
    opinions.found = [det(conf=0.4)]  # hésitant, juste après l'animal
    assert not any(show(103 + i / 4, 22 + i) for i in range(4))
    opinions.found = [det(conf=0.7)]
    assert any(show(104 + i / 4, 26 + i) for i in range(4))


@pytest.mark.parametrize(
    "found",
    [[], [det(conf=0.3)], [det(Category.ANIMAL, conf=0.8), det(conf=0.2)], [det(Category.ANIMAL, conf=0.4)]],
)
def test_when_unsure_the_person_is_announced_at_once_and_asked_only_once(found):
    opinions = Opinions()
    show = watch(opinions)
    opinions.found = found
    assert [show(100 + i / 4, 10 + i) for i in range(20)] == [False, False] + [True] * 18
    assert opinions.asked == 1


def test_at_night_nobody_is_ever_held_back():
    opinions = Opinions()
    show = watch(opinions, np.zeros((90, 160, 3), np.uint8))
    opinions.found = [det(Category.ANIMAL, conf=0.9)]
    assert any(show(100 + i / 4, 10 + i) for i in range(4))
    assert opinions.asked == 0


@pytest.mark.parametrize("asked", [True, False])
def test_presence_uses_the_second_opinion_only_where_asked(asked):
    repository, opinions = Repository(":memory:"), Opinions()
    opinions.found = [det(Category.ANIMAL, conf=0.9)]
    frames = still(20)
    for frame in frames:
        frame.image[..., 0] = 200
    CameraController(
        CameraConfig(id="cam", name="Cam", url="x", check_people=asked), ListSource(frames),
        ScriptedDetector([det(conf=0.8)]), FakeTransport(), MqttView("base"), repository,
        animal_check=opinions,
    ).run()  # fmt: skip
    assert [e.category for e in repository.events()] == ([] if asked else [Category.PERSON])


def alerts(opinions, confirm=("cam",)):
    rule = AlertRule("n", "N", frozenset({Category.PERSON}), frozenset(), 0, 0, 0, frozenset(confirm))
    transport, repository = FakeTransport(), Repository(":memory:")
    CameraController(
        CameraConfig(id="cam", name="Cam", url="x"), ListSource(still(20)), ScriptedDetector([det(conf=0.8)]),
        transport, MqttView("base"), repository, alerts=AlertBook([rule]), animal_check=opinions,
    ).run()  # fmt: skip
    assert [e.category for e in repository.events()] == [Category.PERSON]  # la présence ne change jamais
    return [m.topic for m in transport.messages].count("base/alert")


def test_an_alert_waits_until_the_precise_model_sees_someone():
    class Late(Opinions):
        def detect(self, image):
            found = super().detect(image)
            return found if self.asked > 3 else []

    nobody, elsewhere, faint, late = Opinions(), Opinions(), Opinions(), Late()
    elsewhere.found = [det(x=500, conf=0.9)]
    faint.found = late.found = [det(conf=0.12)]
    assert [alerts(o) for o in (nobody, elsewhere, faint, late)] == [0, 0, 1, 1]
    assert nobody.asked > 3 and faint.asked == 1
    assert alerts(nobody, confirm=()) == 1


def test_the_alert_is_sent_when_no_opinion_can_be_given():
    class Broken(Opinions):
        def detect(self, image):
            raise RuntimeError("boom")

    assert alerts(Broken()) == 1


def test_a_passer_by_does_not_confirm_a_reflection_on_the_property():
    passer, reflection = det(x=20, y=50, h=200, conf=0.8), det(x=500, y=250, h=200, conf=0.8)
    opinions = Opinions()
    for found, expected in (([passer], 0), ([passer, reflection], 1)):
        opinions.found = found
        rule = AlertRule("n", "N", frozenset({Category.PERSON}), frozenset(), 0, 0, 0, frozenset({"cam"}))
        transport = FakeTransport()
        CameraController(
            CameraConfig(id="cam", name="Cam", url="x", property_zone=[[(0, 0.6), (1, 0.6), (1, 1), (0, 1)]]),
            ListSource(still(20)), ScriptedDetector([passer, reflection]), transport, MqttView("base"),
            Repository(":memory:"), alerts=AlertBook([rule]), animal_check=opinions,
        ).run()  # fmt: skip
        assert [m.topic for m in transport.messages].count("base/alert") == expected


def test_person_is_announced_when_the_second_opinion_fails():
    class Broken:
        found = ()

        def detect(self, image, *_):
            raise RuntimeError("modèle")

    show = watch(Broken())
    assert any(show(100 + i / 4, 10 + i) for i in range(4))
    assert ModelCheck(Broken()).label(np.zeros((9, 9, 3), np.uint8)) is None


def stay(show, opinions, seconds, start, x=300):
    """Quelque chose reste au même endroit ; rend, seconde par seconde, si une personne est annoncée."""
    return [show(start + i, x + i % 2) for i in range(seconds)]


def test_steady_thing_never_confirmed_becomes_an_object_and_stays_one():
    opinions = Opinions()
    show = watch(opinions)
    told = stay(show, opinions, 40, 100)
    assert any(told) and not any(told[25:])
    asked = opinions.asked
    assert not any(stay(show, opinions, 300, 140))
    assert opinions.asked - asked <= 11  # rarement redemandé : le modèle est lent
    assert not any(stay(show, opinions, 60, 5000))  # revu bien plus tard, toujours au même endroit


@pytest.mark.parametrize("confidence", [0.15, 0.9])
def test_steady_person_seen_even_faintly_is_never_dropped(confidence):
    opinions = Opinions()
    opinions.found = [det(conf=confidence)]
    assert all(stay(watch(opinions), opinions, 120, 100)[3:])


def test_moving_person_the_precise_model_never_sees_is_kept():
    opinions = Opinions()
    show = watch(opinions)
    assert all([show(100 + i, 100 + 12 * min(i % 20, 20 - i % 20)) for i in range(120)][3:])


def test_someone_taking_the_place_of_the_object_is_announced():
    opinions = Opinions()
    show = watch(opinions)
    stay(show, opinions, 60, 100)
    opinions.found = [det(conf=0.8)]
    assert any(stay(show, opinions, 40, 160))
    beside = watch(second := Opinions())
    stay(beside, second, 60, 100)
    assert any(beside(160 + i / 4, 200) for i in range(8))  # quelqu'un d'autre, à côté


def test_nothing_becomes_an_object_without_an_opinion_or_in_infrared():
    class Broken(Opinions):
        def detect(self, image):
            raise RuntimeError("modèle")

    assert all(stay(watch(broken := Broken()), broken, 90, 100)[3:])
    grey = np.full((360, 640, 3), 90, np.uint8)
    assert all(stay(watch(quiet := Opinions(), grey), quiet, 90, 100)[3:])


GREY = np.full((360, 640, 3), 90, np.uint8)


@pytest.mark.parametrize("image", [COLOUR, GREY])
def test_with_confirmation_only_someone_seen_by_both_models_is_announced(image):
    opinions = Opinions()
    show = watch(opinions, image, confirm=True)
    assert not any(show(100 + i / 4, 300 + i % 2) for i in range(80))  # des sacs, vingt secondes
    assert opinions.asked <= 20  # le modèle est lent
    opinions.found = [det(conf=0.15)]  # quelqu'un arrive devant
    assert any(show(120 + i / 4, 300 + i) for i in range(10))
    opinions.found = []  # déjà admis : un avis manqué ne l'efface pas
    assert show(122.5, 310)


@pytest.mark.parametrize("image", [COLOUR, GREY])
def test_with_confirmation_a_seen_person_is_told_at_once(image):
    opinions = Opinions()
    opinions.found = [det(conf=0.3)]
    show = watch(opinions, image, confirm=True)
    assert [show(100 + i / 4, 10 + i) for i in range(6)] == [False, False] + [True] * 4


def test_with_confirmation_the_person_is_told_when_no_opinion_can_be_given():
    class Broken(Opinions):
        def detect(self, image):
            raise RuntimeError("modèle")

    show = watch(Broken(), confirm=True)
    assert any(show(100 + i / 4, 10 + i) for i in range(4))


def test_presence_is_confirmed_where_asked():
    for found, told in (([], []), ([det(conf=0.9)], [Category.PERSON])):
        repository, opinions = Repository(":memory:"), Opinions()
        opinions.found = found
        CameraController(
            CameraConfig(id="cam", name="Cam", url="x", confirm_people=True), ListSource(still(20)),
            ScriptedDetector([det(conf=0.8)]), FakeTransport(), MqttView("base"), repository,
            animal_check=opinions,
        ).run()  # fmt: skip
        assert [e.category for e in repository.events()] == told


@pytest.mark.parametrize(("seen", "told"), [(0.2, False), (0.4, True)])
def test_confirmation_may_ask_for_more_confidence(seen, told):
    opinions = Opinions()
    opinions.found = [det(conf=seen)]
    show = watch(opinions, confirm=True, score=0.3)
    assert any(show(100 + i / 4, 10 + i) for i in range(8)) is told

import cv2
import numpy as np
import pytest
from helpers import det
from test_animal_check import COLOUR, Opinions

from yolo_personn.__main__ import main
from yolo_personn.config import CameraConfig
from yolo_personn.models.domain import Box
from yolo_personn.services.animal_check import PersonFilter
from yolo_personn.services.pet_check import PetCheck, learn, make_pet_check, rehearse
from yolo_personn.services.tracker import Tracker

BOX = Box(10, 10, 60, 80)


class ByColour:
    """Signature factice : la couleur moyenne."""

    def encode(self, image):
        vector = image.reshape(-1, 3).mean(0) + 1
        return vector / np.linalg.norm(vector)


def group(colour, count=40):
    noise = np.random.default_rng(1).normal(0, 12, (count, 3))
    vectors = np.clip(np.array(colour) + noise, 1, 255)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


PET, PEOPLE = group((40, 90, 160)), group((150, 120, 110))


def plain(colour):
    return np.full((90, 160, 3), colour, np.uint8)


def test_the_pet_is_told_from_people():
    check = PetCheck(ByColour(), learn(PET, PEOPLE))
    assert check.is_pet(plain((40, 90, 160)), BOX)
    assert not check.is_pet(plain((150, 120, 110)), BOX)
    assert rehearse(PET, PEOPLE) == (40, 0)


def test_few_photos_of_people_weigh_as_much_as_many_of_the_pet():
    model = learn(group((40, 90, 160), 400), PEOPLE)
    assert (model.score(PEOPLE) < 0).all()


@pytest.mark.parametrize("box", [Box(200, 10, 260, 80), Box(-30, -30, -5, -5)])
def test_outside_the_image_nobody_is_discarded(box):
    assert not PetCheck(ByColour(), learn(PET, PEOPLE)).is_pet(plain((40, 90, 160)), box)


def test_without_an_opinion_the_person_is_kept(tmp_path):
    class Broken:
        def encode(self, image):
            raise RuntimeError

    assert not PetCheck(Broken(), learn(PET, PEOPLE)).is_pet(COLOUR, BOX)
    assert make_pet_check(ByColour(), str(tmp_path / "absent.npz")) is None
    (tmp_path / "abime.npz").write_bytes(b"xx")
    assert make_pet_check(ByColour(), str(tmp_path / "abime.npz")) is None
    assert make_pet_check(None, "x") is None


@pytest.mark.parametrize(("colour", "announced"), [((40, 90, 160), False), ((150, 120, 110), True)])
def test_someone_seen_by_the_precise_model_is_announced_unless_it_is_the_pet(tmp_path, colour, announced):
    learn(PET, PEOPLE).save(tmp_path / "animal.npz")
    opinions = Opinions()
    opinions.found = [det(x=10, y=10, w=50, h=70, conf=0.8)]
    people = PersonFilter(opinions, True, 0.3, make_pet_check(ByColour(), str(tmp_path / "animal.npz")))
    tracker, image = Tracker(), plain(colour)
    shown = [people.keep(image, tracker.update(opinions.found, 100 + i / 4), 100 + i / 4) for i in range(8)]
    assert any(shown) is announced


def test_the_pet_alone_is_not_enough_to_configure():
    with pytest.raises(ValueError, match="confirm_people"):
        CameraConfig(id="a", name="A", url="u", check_pet=True)


def test_learning_from_two_folders(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("yolo_personn.services.image_encoder.make_encoder", lambda _model: ByColour())
    (tmp_path / "c.yaml").write_text("mqtt: {host: h}\ncameras: [{id: a, name: A, url: u}]", encoding="utf-8")
    for name, colour in (("pet", (40, 90, 160)), ("people", (150, 120, 110))):
        (tmp_path / name).mkdir()
        for i in range(30):
            cv2.imwrite(str(tmp_path / name / f"{i:02}.png"), plain(colour)[: 20 + i])
    assert main(["-c", "c.yaml", "learn-pet", "pet", "people"]) == 0
    assert "30 photo(s) sur 30" in capsys.readouterr().out
    assert make_pet_check(ByColour(), "data/animal.npz").is_pet(plain((40, 90, 160)), BOX)
    (tmp_path / "people" / "00.png").unlink()
    assert main(["-c", "c.yaml", "learn-pet", "pet", "people"]) == 2

import cv2
import numpy as np
import pytest

from yolo_personn.config import ConfigError, ObjectConfig
from yolo_personn.models.repository import Repository
from yolo_personn.services.object_watch import ObjectMatcher, ObjectWatcher

PARTS = [(0.40, 0.40, 0.50, 0.55), (0.55, 0.35, 0.70, 0.45), (0.65, 0.50, 0.75, 0.65), (0.5, 0.6, 0.62, 0.7)]
WALL = (0.05, 0.02, 0.30, 0.18)


def scene(trailer=True, dx=0, dy=0, angle=0, load=0, light=1.0, wall=True):
    """Gravier, un mur fixe et une remorque faite de barres claires, avec un chargement variable."""
    noise = np.random.default_rng(load + 5).normal(size=(540, 960, 1))
    image = np.repeat(80 + 12 * noise, 3, axis=2).clip(0, 255).astype(np.uint8)
    if wall:
        for x in range(50, 290, 30):
            cv2.rectangle(image, (x, 12), (x + 14, 90), (200, 200, 200), -1)
    if trailer:
        layer = np.zeros_like(image)
        bars = [
            ((390, 260), (560, 230)),
            ((390, 260), (560, 300)),
            ((540, 200), (690, 215)),
            ((690, 215), (680, 350)),
        ]
        for a, b in [*bars, ((520, 350), (680, 350)), ((540, 200), (520, 350)), ((560, 330), (590, 370))]:
            cv2.line(layer, a, b, (230, 230, 230), 5)
        cv2.circle(layer, (570 + 5 * load, 270), 14, (90, 160, 220), -1)
        matrix = cv2.getRotationMatrix2D((560, 270), angle, 1)
        matrix[:, 2] += (dx, dy)
        layer = cv2.warpAffine(layer, matrix, (960, 540))
        image = np.where(layer > 0, layer, image)
    return (image * light).clip(0, 255).astype(np.uint8)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "ref.png"
    cv2.imwrite(str(path), scene())
    return ObjectConfig(id="r", name="Remorque", references=[path], parts=PARTS, landmark=WALL)


def test_object_is_recognised_whatever_its_load_light_or_exact_position(config):
    matcher = ObjectMatcher(config)
    for changes in ({"load": 7}, {"light": 0.3}, {"dx": 40, "dy": -20}, {"angle": 5, "load": 3}):
        assert matcher.verdict(scene(**changes))[0] is True, changes


def test_absence_needs_a_readable_image(config):
    matcher = ObjectMatcher(config)
    assert matcher.verdict(scene(trailer=False, load=2))[0] is False
    assert matcher.verdict(scene(trailer=False, wall=False))[0] is None
    assert matcher.verdict(np.zeros((540, 960, 3), np.uint8))[0] is None


def test_unreadable_reference_is_refused(config, tmp_path):
    broken = config.model_copy(update={"references": [tmp_path / "absent.png"]})
    with pytest.raises(ConfigError, match="référence"):
        ObjectMatcher(broken)


class Said:
    """Verdicts écrits d'avance, un toutes les dix secondes."""

    def __init__(self, verdicts):
        self._verdicts = iter(verdicts)

    def verdict(self, image):
        return next(self._verdicts), 0.0


def play(config, verdicts, repository=None, start=1000.0):
    repository = repository or Repository(":memory:")
    watcher = ObjectWatcher("cam", config, repository, matcher=Said(verdicts))
    told = [watcher.update(None, start + 10 * i) for i in range(len(verdicts))]
    return watcher, [(s.occupied, s.since) for s in told if s], repository


def test_state_changes_only_after_steady_proof(config):
    here, gone = [True] * 6, [False] * 14
    watcher, told, repository = play(config, here + gone + here)
    assert told == [(True, None), (False, 1060), (True, 1200)]
    assert [(c.occupied, c.at) for c in repository.spot_changes()] == [(False, 1060), (True, 1200)]
    # quelqu'un devant, ou une image douteuse : l'état précédent reste
    for doubt in ([False] * 5 + [None], [None] * 30, [False] * 11 + [True]):
        assert play(config, here + doubt * 3)[1] == [(True, None)]


def test_short_restart_keeps_the_date_and_a_change_during_it_is_noticed(config):
    _, _, repository = play(config, [False] * 14 + [True] * 6)
    _, told, _ = play(config, [True] * 6, repository, start=1300)
    assert told == [(True, 1140)] and len(repository.spot_changes()) == 1
    _, told, _ = play(config, [False] * 14, repository, start=1500)
    assert told == [(False, 1500)] and len(repository.spot_changes()) == 2
    assert play(config, [False] * 14, repository, start=90000)[1] == [(False, None)]


def shade(image):
    """Nuit : l'objet se devine à peine, le mur reste éclairé."""
    dark = (image * 0.12 + 20).astype(np.uint8)
    dark[:110, :300] = image[:110, :300]
    noise = np.random.default_rng(int(image.sum()) % 1000).normal(0, 1.5, dark.shape[:2] + (1,))
    return (dark + noise).clip(0, 255).astype(np.uint8)


def test_object_hardly_visible_is_compared_with_itself(config, monkeypatch):
    matcher = ObjectMatcher(config)
    assert matcher.verdict(scene())[0] is True
    monkeypatch.setattr("yolo_personn.services.object_watch.PRESENT", 2)  # ne ressemble plus aux références
    monkeypatch.setattr("yolo_personn.services.object_watch.ABSENT", 1)
    assert [matcher.verdict(shade(scene(load=n)))[0] for n in (0, 1, 2)] == [True] * 3
    assert [matcher.verdict(shade(scene(trailer=False, load=n)))[0] for n in (3, 4)] == [False] * 2
    assert matcher.verdict(shade(scene()))[0] is True  # de retour


def test_after_a_restart_only_a_very_clear_absence_counts(config, monkeypatch):
    image = scene(trailer=False, load=2)
    score = ObjectMatcher(config).verdict(image)[1]
    for limit, found in ((score + 0.01, False), (score - 0.01, None)):
        monkeypatch.setattr("yolo_personn.services.object_watch.ABSENT_UNSEEN", limit)
        assert ObjectMatcher(config).verdict(image)[0] is found

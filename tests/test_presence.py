from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.services.presence import PresenceEngine
from yolo_personn.services.tracker import Track


def track(category=Category.PERSON, conf=0.8, label=None):
    t = Track(category, 0)
    t.add(det(category, conf=conf, label=label), 0, 120)
    return t


def test_start_then_end_share_id_and_duration_stops_at_last_sighting():
    engine = PresenceEngine("cam", clear_s=10)
    (start,) = engine.update([track()], 100)
    assert start.ended_at is None
    assert engine.update([track()], 105) == []
    assert engine.update([], 115) == []
    (end,) = engine.update([], 115.1)
    assert (end.id, end.started_at, end.ended_at) == (start.id, 100, 105)


def test_short_occlusion_keeps_presence():
    engine = PresenceEngine("cam", clear_s=10)
    engine.update([track()], 0)
    assert engine.update([], 8) == [] and engine.update([track()], 9) == [] and engine.update([], 18) == []


def test_categories_are_independent():
    engine = PresenceEngine("cam", clear_s=10)
    changes = engine.update([track(), track(Category.ANIMAL)], 0)
    assert {c.category for c in changes} == {Category.PERSON, Category.ANIMAL}


def test_return_after_long_gap_is_a_new_event():
    engine = PresenceEngine("cam", clear_s=10)
    (first,) = engine.update([track()], 0)
    ended, started = engine.update([track()], 60)
    assert ended.id == first.id and ended.ended_at == 0
    assert started.id != first.id and started.ended_at is None


def test_best_sighting_gives_label():
    engine = PresenceEngine("cam", clear_s=10)
    (event,) = engine.update([track(Category.ANIMAL, 0.5, "dog")], 0)
    engine.update([track(Category.ANIMAL, 0.9, "cat")], 1)
    assert (event.label, event.confidence) == ("cat", 0.9)


def test_close_ends_everything():
    engine = PresenceEngine("cam", clear_s=10)
    engine.update([track()], 0)
    assert [e.ended_at for e in engine.close()] == [0] and engine.close() == []

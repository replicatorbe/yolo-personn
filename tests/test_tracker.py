from helpers import det

from yolo_personn.models.domain import Category
from yolo_personn.services.tracker import Tracker

CAR = Category.VEHICLE


def feed(tracker, frames, start=0.0, step=0.25):
    return [bool(tracker.update(dets, start + i * step)) for i, dets in enumerate(frames)]


def test_person_needs_three_hits():
    assert feed(Tracker(), [[det()]] * 4) == [False, False, True, True]


def test_isolated_false_detections_are_ignored():
    frames = [[det()] if i % 10 == 0 else [] for i in range(60)]
    assert not any(feed(Tracker(), frames))


def test_still_person_counts_forever():
    assert all(feed(Tracker(rest_after_s=5), [[det()]] * 100)[2:])


def test_parked_car_never_counts_despite_jitter():
    frames = [[det(CAR, x=100 + (i % 3) * 4, w=200, h=100)] for i in range(200)]
    assert not any(feed(Tracker(), frames))


def test_neighbour_parked_cars_flickering_do_not_look_like_motion():
    a, b = det(CAR, x=100, w=100, h=60), det(CAR, x=210, w=100, h=60)
    pattern = [[a, b], [a], [b], [a, b], [b], [a]]
    frames = [[a, b]] * 4 + pattern * 40
    assert not any(feed(Tracker(), frames))


def test_moving_car_counts():
    frames = [[det(CAR, x=50 + 30 * i, w=100, h=60)] for i in range(12)]
    assert any(feed(Tracker(), frames))


def test_fast_car_without_overlap_is_followed():
    frames = [[det(CAR, x=120 * i, w=90, h=60)] for i in range(7)]
    assert any(feed(Tracker(), frames))


def test_car_coming_straight_at_the_camera_counts():
    frames = [[det(CAR, x=300 - 6 * i, y=200 - 4 * i, w=60 + 12 * i, h=40 + 8 * i)] for i in range(12)]
    assert any(feed(Tracker(), frames))


def test_car_that_parks_stops_counting_then_counts_when_leaving():
    tracker = Tracker(rest_after_s=10)
    arrive = [[det(CAR, x=50 + 30 * i, w=100, h=60)] for i in range(10)]
    parked = [[det(CAR, x=320, w=100, h=60)]] * 80
    leave = [[det(CAR, x=320 + 30 * i, w=100, h=60)] for i in range(10)]
    result = feed(tracker, arrive + parked + leave)
    assert result[9] and not result[85] and result[-1]


def test_scene_change_forgets_moving_objects_but_not_people():
    tracker = Tracker()
    frames = [[det(), det(CAR, x=300 + 30 * i, w=100, h=60)] for i in range(10)]
    feed(tracker, frames)
    tracker.reset_scene()
    seen = tracker.update([det(), det(CAR, x=600, w=100, h=60)], 2.5)
    assert [t.category for t in seen] == [Category.PERSON]


def test_parked_neighbours_detected_in_turn_from_the_start_do_not_count():
    a, b = det(CAR, x=100, w=100, h=60), det(CAR, x=210, w=100, h=60)
    for first in ([a], [b], [b]), ([a], [b], [a]), ([a], [a], [b]):
        assert not any(feed(Tracker(), list(first) + [[a, b]] * 20))

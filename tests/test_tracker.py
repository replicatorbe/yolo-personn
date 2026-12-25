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


def frozen(i, conf=0.5):
    return [det(x=100 + i % 3, conf=conf)]


def test_object_taken_for_a_person_does_not_count():
    tracker = Tracker()
    assert not any(feed(tracker, [frozen(i) for i in range(12)]))
    assert not any(feed(tracker, [frozen(i) for i in range(200)], start=60))  # endroit retenu
    walking = [[det(x=100 + 12 * i, conf=0.5)] for i in range(8)]
    assert any(feed(tracker, walking, start=200))


def test_still_unsure_person_counts_after_a_while_and_sure_one_at_once():
    assert feed(Tracker(), [frozen(i) for i in range(60)])[-1]
    assert feed(Tracker(), [frozen(i, conf=0.8) for i in range(3)])[-1]


def dog(i, category=Category.ANIMAL):
    return det(
        category, x=100 + 20 * i, w=120, h=90, label="dog" if category is Category.ANIMAL else "person"
    )


def test_dog_read_as_a_person_stays_a_dog():
    tracker = Tracker()
    feed(tracker, [[dog(i)] for i in range(8)])
    for i in range(8, 14):
        (track,) = tracker.update([dog(i, Category.PERSON)], i * 0.25)
        assert (track.category, track.label) == (Category.ANIMAL, "dog")


def test_person_where_the_dog_was_is_reported_within_seconds():
    tracker = Tracker()
    feed(tracker, [[dog(i)] for i in range(8)])
    person = [det(x=210 + 5 * (i % 2), y=20, w=80, h=170) for i in range(40)]
    seen = [tracker.update([p], 2 + i * 0.25) for i, p in enumerate(person)]
    assert any(t.category is Category.PERSON for tracks in seen[:30] for t in tracks)


def test_dog_lying_down_stays_a_dog_but_not_forever():
    tracker = Tracker()
    feed(tracker, [[dog(i)] for i in range(8)])
    seen = [tracker.update([dog(8 + i % 2, Category.PERSON)], 2 + i * 0.25) for i in range(200)]
    first = next(i for i, ts in enumerate(seen) if any(t.category is Category.PERSON for t in ts))
    assert 100 <= first <= 140  # environ 30 s


def test_object_whose_box_wavers_is_still_an_object_but_a_leaning_person_is_not():
    boxes = [(0, 200), (8, 192), (21, 180), (29, 172)]  # x, largeur : 82 % du cadre au moins en commun
    assert not any(feed(Tracker(), [[det(x=100 + x, w=w, h=280, conf=0.49)] for x, w in boxes]))
    assert feed(Tracker(), [[det(x=100 + 35 * (i % 2), w=200, h=280, conf=0.49)] for i in range(4)])[-1]


def test_person_walking_the_dog_is_seen_at_once():
    tracker = Tracker()
    frames = [[dog(i), det(x=60 + 20 * i, y=20, w=80, h=200)] for i in range(4)]
    seen = [tracker.update(f, i * 0.25) for i, f in enumerate(frames)]
    assert {t.category for t in seen[-1]} == {Category.PERSON, Category.ANIMAL}


def test_steady_glare_is_ignored_even_when_sure_but_only_where_asked():
    glare = [[det(x=100 + i % 2, w=200, h=400, conf=0.75)] for i in range(16)]
    assert any(feed(Tracker(), glare))
    tracker = Tracker(steady_glare=True)
    assert not any(feed(tracker, glare)) and not any(feed(tracker, glare, start=60))
    visitor = [[det(x=100 + 30 * (i % 2), w=200, h=400, conf=0.75)] for i in range(4)]
    assert feed(tracker, visitor, start=120)[-1]
    assert feed(Tracker(steady_glare=True), [[det(conf=0.9)]] * 3)[-1]

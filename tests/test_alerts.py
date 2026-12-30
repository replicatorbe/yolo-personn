from dataclasses import replace
from datetime import datetime

from yolo_personn.models.alerts import AlertBook, AlertRule
from yolo_personn.models.domain import Category, PresenceEvent


def at(hour, minute=0, day=10):
    return datetime(2026, 1, day, hour, minute).timestamp()


def rule(start=23 * 60, end=6 * 60, cameras=(), repeat_s=300):
    return AlertRule("nuit", "Nuit", frozenset({Category.PERSON}), frozenset(cameras), start, end, repeat_s)


def someone(ts, camera="jardin", category=Category.PERSON):
    return PresenceEvent(camera, category, str(category), 0.8, ts, ts)


def test_hours_across_midnight():
    assert [rule().active(at(h)) for h in (22, 23, 0, 5, 6, 12)] == [False, True, True, True, False, False]
    assert [rule(8 * 60, 18 * 60).active(at(h)) for h in (7, 8, 17, 18)] == [False, True, True, False]
    assert rule(0, 0).active(at(12))


def test_one_alert_per_presence_and_a_delay_for_all_cameras():
    book, ts = AlertBook([rule()]), at(23, 30)
    first, second = someone(ts), someone(ts, "allee")
    assert [a.event for a in book.check([first], ts)] == [first]
    assert book.check([first, second], ts + 60) == []
    assert [a.event for a in book.check([first, second], ts + 301)] == [second]  # toujours là après le délai
    assert book.check([first, second], ts + 3600) == []


def test_a_rule_may_wait_for_a_second_opinion():
    ts, event = at(23, 30), someone(at(23, 30))
    book = AlertBook([replace(rule(), confirm=frozenset({"jardin"}))])
    assert book.check([event], ts, lambda e: False) == []
    assert len(book.check([event], ts + 1, lambda e: True)) == 1  # la présence dure : la question est reposée
    assert book.check([event], ts + 400, lambda e: True) == []
    elsewhere = AlertBook([replace(rule(), confirm=frozenset({"allee"}))])
    assert len(elsewhere.check([event], ts, lambda e: False)) == 1
    assert len(AlertBook([rule()]).check([event], ts, lambda e: False)) == 1  # sans l'option, rien ne change


def test_filters():
    book, ts = AlertBook([rule(cameras=["allee"])]), at(23, 30)
    assert book.check([someone(ts), someone(ts, "allee", Category.ANIMAL)], ts) == []
    assert len(book.check([someone(ts, "allee")], ts)) == 1


def test_person_already_there_when_the_period_starts():
    book, event = AlertBook([rule()]), someone(at(22, 58))
    assert book.check([event], at(22, 59)) == []
    assert len(book.check([event], at(23))) == 1

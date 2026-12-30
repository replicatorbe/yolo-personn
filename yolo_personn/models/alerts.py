"""Règles d'alerte : qui, où, à quelles heures."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

from yolo_personn.models.domain import Category, PresenceEvent


@dataclass(frozen=True, slots=True)
class AlertRule:
    id: str
    name: str
    categories: frozenset[Category]
    cameras: frozenset[str]  # vide : toutes
    start: int  # minutes depuis minuit, heure locale
    end: int
    repeat_s: float
    confirm: frozenset[str] = frozenset()  # caméras où demander un second avis avant d'alerter

    def active(self, ts: float) -> bool:
        now = datetime.fromtimestamp(ts)
        minute = now.hour * 60 + now.minute
        if self.start == self.end:
            return True
        if self.start < self.end:
            return self.start <= minute < self.end
        return minute >= self.start or minute < self.end  # la plage passe minuit

    def concerns(self, event: PresenceEvent) -> bool:
        return event.category in self.categories and (not self.cameras or event.camera_id in self.cameras)


@dataclass(frozen=True, slots=True)
class Alert:
    rule: AlertRule
    event: PresenceEvent
    at: float


class AlertBook:
    """Une alerte par présence, et un délai entre deux alertes d'une même règle, toutes caméras confondues."""

    def __init__(self, rules: Iterable[AlertRule]):
        self._rules = list(rules)
        self._lock = threading.Lock()  # partagé par les caméras
        self._last: dict[str, float] = {}
        self._told: dict[str, str] = {}  # (règle, caméra, catégorie) -> présence déjà signalée

    def check(
        self, present: Iterable[PresenceEvent], ts: float, sure: Callable[[PresenceEvent], bool] | None = None
    ) -> list[Alert]:
        """`sure` : second avis des règles `confirm`. Sans son accord, la présence sera reproposée."""
        alerts = []
        for event in present:
            for rule in self._rules:
                if not self._due(rule, event, ts):
                    continue
                if event.camera_id in rule.confirm and sure is not None and not sure(event):
                    continue
                with self._lock:  # l'avis est lent : une autre caméra a pu alerter entre-temps
                    if self._due(rule, event, ts):
                        self._last[rule.id], self._told[self._key(rule, event)] = ts, event.id
                        alerts.append(Alert(rule, event, ts))
        return alerts

    def _due(self, rule: AlertRule, event: PresenceEvent, ts: float) -> bool:
        if (
            not rule.concerns(event)
            or not rule.active(ts)
            or self._told.get(self._key(rule, event)) == event.id
        ):
            return False
        return ts - self._last.get(rule.id, float("-inf")) >= rule.repeat_s

    @staticmethod
    def _key(rule: AlertRule, event: PresenceEvent) -> str:
        return f"{rule.id}/{event.camera_id}/{event.category}"

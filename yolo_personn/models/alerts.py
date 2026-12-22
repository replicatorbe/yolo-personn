"""Règles d'alerte : qui, où, à quelles heures."""

from __future__ import annotations

import threading
from collections.abc import Iterable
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

    def check(self, present: Iterable[PresenceEvent], ts: float) -> list[Alert]:
        alerts = []
        with self._lock:
            for event in present:
                for rule in self._rules:
                    key = f"{rule.id}/{event.camera_id}/{event.category}"
                    if not rule.concerns(event) or not rule.active(ts) or self._told.get(key) == event.id:
                        continue
                    if ts - self._last.get(rule.id, float("-inf")) < rule.repeat_s:
                        continue
                    self._last[rule.id], self._told[key] = ts, event.id
                    alerts.append(Alert(rule, event, ts))
        return alerts

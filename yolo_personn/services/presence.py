"""Transforme les objets suivis en états présent / absent et en événements."""

from __future__ import annotations

from yolo_personn.models.domain import Category, PresenceEvent
from yolo_personn.services.tracker import Track


class PresenceEngine:
    def __init__(self, camera_id: str, clear_s: float):
        self._camera_id = camera_id
        self._clear_s = clear_s
        self._open: dict[Category, PresenceEvent] = {}

    @property
    def open(self) -> dict[Category, PresenceEvent]:
        return self._open

    def update(self, tracks: list[Track], ts: float) -> list[PresenceEvent]:
        """Rend les événements ouverts ou clos (`ended_at` renseigné) à cet instant."""
        # clore d'abord : après une longue coupure, un retour est une nouvelle présence
        changes = [self._end(e) for e in list(self._open.values()) if ts - e.last_seen > self._clear_s]
        for track in sorted(tracks, key=lambda t: t.confidence, reverse=True):
            event = self._open.get(track.category)
            if event is None:
                event = PresenceEvent(self._camera_id, track.category, track.label, track.confidence, ts, ts)
                self._open[track.category] = event
                changes.append(event)
                continue
            event.last_seen = ts
            if track.confidence > event.confidence:
                event.confidence, event.label = track.confidence, track.label
        return changes

    def _end(self, event: PresenceEvent) -> PresenceEvent:
        del self._open[event.category]
        event.ended_at = event.last_seen
        return event

    def close(self) -> list[PresenceEvent]:
        """Arrêt de l'application : aucun événement ne reste sans fin."""
        return [self._end(e) for e in list(self._open.values())]

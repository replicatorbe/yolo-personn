"""Suit les places d'une caméra : occupée ou vide, et par quel véhicule."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from yolo_personn.config import SpotConfig
from yolo_personn.models.parking import (
    OTHER,
    Movement,
    ParkedPlates,
    SpotChange,
    SpotState,
    VehicleSightings,
)
from yolo_personn.models.plates import Passage, clean, compatible
from yolo_personn.models.repository import Repository, identify
from yolo_personn.services.car_check import CarCheck
from yolo_personn.services.parking import SpotWatcher

log = logging.getLogger(__name__)
BEFORE_S = 300.0  # entre la plaque lue à l'entrée et la voiture garée
AFTER_S = 30.0
LATE_S = 180.0  # une plaque n'est parfois rendue qu'une fois le véhicule jugé immobile, après 2 minutes
LEAVING_S = 60.0  # une voiture qui part est relue par les caméras suivantes : ce n'est pas une arrivée
SAVE_EVERY_S = 60.0
RESUME_S = 900.0  # arrêt plus long : la voiture a pu être remplacée


class SpotKeeper:
    def __init__(
        self,
        camera_id: str,
        spots: list[SpotConfig],
        parked: ParkedPlates,
        repository: Repository,
        record: bool = True,
        sightings: VehicleSightings | None = None,
        car_check: CarCheck | None = None,
    ):
        self._camera_id = camera_id
        self._watchers = [(s, SpotWatcher(s, car_check)) for s in spots]
        self._parked = parked
        self._repository = repository
        self._record = record
        self._sightings = sightings or VehicleSightings()
        self._foreign: tuple[str, float] | None = None  # dernière plaque étrangère lue par cette caméra
        self._left: dict[str, float] = {}  # dernier départ de chaque place
        self._saved = float("-inf")
        self._movements: list[Movement] = []
        for spot in spots:
            parked.expect(spot.plate)

    @property
    def states(self) -> list[SpotState]:
        return [w.state for _, w in self._watchers if w.state is not None]

    @property
    def unidentified(self) -> bool:
        """Une seule place, dont la voiture reste à identifier : une plaque lue sur place est la sienne."""
        return len(self._watchers) == 1 and any(s.unidentified for s in self.states)

    def take_movements(self) -> list[Movement]:
        """Arrivées et départs depuis le dernier appel."""
        taken, self._movements = self._movements, []
        return taken

    def passage(self, passage: Passage) -> None:
        """Plaque d'un véhicule en mouvement."""
        if self._parked.usual(passage.plate):
            self._parked.saw(passage.plate, passage.seen_at)
        else:
            self._foreign = (passage.plate, passage.seen_at)

    def read_on_spot(self, plate: str) -> list[SpotState]:
        """Plaque lue sur la voiture garée."""
        if not self.unidentified:
            return []
        spot, watcher = self._watchers[0]
        return [self._identified(spot, watcher, plate)]

    def update(self, image: np.ndarray, ts: float) -> list[SpotState]:
        """Rend les places dont l'état ou l'identité vient de changer."""
        changed = []
        for spot, watcher in self._watchers:
            before = watcher.state
            state = watcher.update(image, ts, self._read_at(spot, ts), self._seen_at(spot))
            if state is not None:
                changed.append(self._changed(spot, watcher, before, state, ts))
            elif before is not None and before.unidentified and ts - (before.since or 0) <= LATE_S:
                if plate := self._arrival(spot, before):
                    changed.append(self._identified(spot, watcher, plate))
        if changed or ts - self._saved >= SAVE_EVERY_S:
            self._save(ts)
        return changed

    def _changed(
        self, spot: SpotConfig, watcher: SpotWatcher, before: SpotState | None, state: SpotState, ts: float
    ) -> SpotState:
        label = state.name
        if before is None:
            state = self._resumed(spot, state, ts)
        self._log(spot, "occupée" if state.occupied else "vide", f"grain {watcher.grain:.3f}")
        if state.occupied:
            if before is not None and (plate := self._arrival(spot, state)):
                state = self._with_plate(spot, state, plate)
            label = state.label
        elif before is not None:
            if before.unidentified and (plate := self._departure(spot, state)):
                before = self._identified(spot, watcher, plate, before)
            label = before.label
            self._left[spot.id] = state.since or ts
        watcher.state = state
        self._parked.set(spot.plate, state.occupied and state.usual is not False)
        if before is not None:
            car = state if state.occupied else before
            self._movements.append(
                Movement(
                    spot.id,
                    state.occupied,
                    state.since or ts,
                    car.vehicle,
                    self._group(spot, car),
                    car.usual,
                )
            )
        if self._record and before is not None:
            self._repository.add_spot_change(
                SpotChange(self._camera_id, label, state.occupied, state.since or ts)
            )
        return state

    def _between(self, spot: SpotConfig, start: float, end: float) -> str | None:
        """Plaque lue en dernier pendant cet intervalle."""
        reads = [(self._parked.last_seen(spot.plate), spot.plate)]
        if self._foreign is not None:
            reads.append((self._foreign[1], self._foreign[0]))
        reads = [(at, plate) for at, plate in reads if start <= at <= end]
        return max(reads)[1] if reads else None

    def _read_at(self, spot: SpotConfig, ts: float) -> float | None:
        """Voiture habituelle lue à l'instant, hors de son propre départ."""
        left = self._left.get(spot.id, float("-inf")) + LEAVING_S
        read_at = self._parked.last_seen(spot.plate) if spot.plate else float("-inf")
        return read_at if read_at >= max(ts - BEFORE_S, left) else None

    def _seen_at(self, spot: SpotConfig) -> float | None:
        """Dernière voiture vue sur le chemin, sauf celle qui vient de partir ; None : non surveillé."""
        if not spot.seen_by:
            return None
        seen_at = self._sightings.last(spot.seen_by)
        return seen_at if seen_at >= self._left.get(spot.id, float("-inf")) + LEAVING_S else float("-inf")

    def _arrival(self, spot: SpotConfig, state: SpotState) -> str | None:
        if not spot.plate or state.since is None:
            return None
        start = max(state.since - BEFORE_S, self._left.get(spot.id, float("-inf")) + LEAVING_S)
        return self._between(spot, start, state.since + AFTER_S)

    def _departure(self, spot: SpotConfig, state: SpotState) -> str | None:
        if state.since is None:
            return None
        return self._between(spot, state.since - AFTER_S, state.since + LEAVING_S)

    def _with_plate(self, spot: SpotConfig, state: SpotState, plate: str) -> SpotState:
        if compatible(plate, spot.plate):
            return replace(state, vehicle=spot.name, usual=True)
        vehicle = identify(plate, self._repository.vehicles())
        return replace(state, vehicle=vehicle.name if vehicle else OTHER, usual=False)

    def _group(self, spot: SpotConfig, car: SpotState) -> str | None:
        if car.vehicle is None:
            return None
        vehicles = self._repository.vehicles()
        if car.usual:
            known = identify(clean(spot.plate), vehicles)
            return known.group if known else None
        return next((v.group for v in vehicles if v.name == car.vehicle), None)

    def _identified(
        self, spot: SpotConfig, watcher: SpotWatcher, plate: str, state: SpotState | None = None
    ) -> SpotState:
        """Donne après coup son identité à la voiture garée, y compris dans l'historique."""
        old = state or watcher.state
        new = watcher.state = self._with_plate(spot, old, plate)
        self._parked.set(spot.plate, new.usual is not False)
        self._log(spot, "identifiée", "voiture habituelle" if new.usual else "autre véhicule")
        if self._record and old.since is not None:
            self._repository.rename_arrival(self._camera_id, old.since, old.label, new.label)
        return new

    def _resumed(self, spot: SpotConfig, state: SpotState, ts: float) -> SpotState:
        saved = self._repository.spot(self._camera_id, state.spot_id) if self._record else None
        if saved is None or ts - saved.seen > RESUME_S:
            return state
        if spot.seen_by and state.occupied and not saved.occupied:
            return replace(
                state, occupied=False, since=saved.since
            )  # vide à l'arrêt : l'arrivée reste à prouver
        if saved.occupied != state.occupied:
            return state
        return replace(state, since=saved.since, vehicle=saved.vehicle, usual=saved.usual)

    def _save(self, ts: float) -> None:
        self._saved = ts
        if self._record:
            for state in self.states:
                self._repository.save_spot(self._camera_id, state, ts)

    def _log(self, spot: SpotConfig, what: str, detail: str) -> None:
        # jamais la plaque
        log.info("%s : place %s %s (%s)", self._camera_id, spot.id, what, detail)

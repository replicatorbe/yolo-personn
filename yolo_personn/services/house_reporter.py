"""Publie l'état de la maison, partagé par toutes les caméras."""

from __future__ import annotations

import threading
from collections.abc import Iterable

from yolo_personn.models.gate_stay import GateVehicle
from yolo_personn.models.house import House, HouseState, Place
from yolo_personn.models.parking import Movement, SpotState
from yolo_personn.models.traffic import StreetPass
from yolo_personn.services.mqtt import Transport
from yolo_personn.views.mqtt_messages import MqttView


class HouseReporter:
    def __init__(self, transport: Transport, view: MqttView, cameras: Iterable[str]):
        self._transport = transport
        self._view = view
        self._house = House(cameras)
        self._last: HouseState | None = None
        self._today: tuple[str, dict[str, int]] | None = None
        self._lock = threading.Lock()  # tenu pendant l'envoi : les états partent dans l'ordre

    def set_online(self, camera_id: str, online: bool, ts: float) -> None:
        with self._lock:
            self._house.set_online(camera_id, online)
            self._report(ts)

    def people(self, camera_id: str, places: Iterable[Place], ts: float, clear_s: float) -> None:
        with self._lock:
            for place in places:
                self._house.seen(camera_id, place, ts + clear_s)
            self._report(ts)

    def waiting(self, camera_id: str, camera_name: str, ts: float) -> None:
        with self._lock:
            inside = Place.PROPERTY in self._house.state(ts).places
            self._transport.send(self._view.waiting(camera_id, camera_name, inside, ts))

    def car(self, spot: SpotState) -> None:
        if spot.by_plate:
            self._transport.send(self._view.car(spot))

    def object(self, state: SpotState) -> None:
        self._transport.send(self._view.object(state))

    def movement(self, movement: Movement) -> None:
        self._transport.send(self._view.movement(movement))

    def entrance(self, camera_id: str, entering: bool, ts: float) -> None:
        self._transport.send(self._view.entrance(camera_id, entering, ts))

    def gate_vehicle(self, vehicle: GateVehicle | None, photo: bytes | None) -> None:
        if photo is not None:  # avant l'état : une notification peut alors la montrer
            self._transport.send(self._view.gate_photo(photo))
        for message in self._view.gate_vehicle(vehicle):
            self._transport.send(message)

    def street_pass(self, street_pass: StreetPass) -> None:
        self._transport.send(self._view.street_pass(street_pass))

    def traffic_today(self, day: str, counts: dict[str, int]) -> None:
        with self._lock:
            if self._today != (day, counts):
                self._today = (day, counts)
                self._transport.send(self._view.traffic_today(day, counts))

    def close(self, ts: float) -> None:
        with self._lock:
            self._house.clear()
            self._report(ts)

    def _report(self, ts: float) -> None:
        state, last = self._house.state(ts), self._last
        if state == last:
            return
        self._last = state
        self._transport.send(self._view.people(state))
        if last is None or state.offline != last.offline:
            self._transport.send(self._view.surveillance(state))

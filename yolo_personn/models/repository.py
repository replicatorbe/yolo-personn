"""Base SQLite des véhicules connus et des passages."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from yolo_personn.models.plates import Passage, Vehicle, compatible, contains

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (plate TEXT PRIMARY KEY, name TEXT NOT NULL, grp TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, seen_at REAL NOT NULL,
    plate TEXT NOT NULL, confidence REAL NOT NULL, readings INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_seen_at ON passages (seen_at);
"""


def identify(plate: str, vehicles: list[Vehicle]) -> Vehicle | None:
    """Véhicule connu correspondant ; None si une lecture partielle en désigne plusieurs."""
    exact = [v for v in vehicles if v.plate == plate]
    matches = exact or [v for v in vehicles if compatible(v.plate, plate)]
    return matches[0] if len(matches) == 1 else None


class PlateRepository:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            # données personnelles : lisibles par le seul propriétaire, dès la création
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            path.chmod(0o600)
        self._lock = threading.Lock()  # une connexion partagée par les threads des caméras
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def save_vehicle(self, vehicle: Vehicle) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO vehicles VALUES (?, ?, ?)",
                (vehicle.plate, vehicle.name, vehicle.group),
            )

    def remove_vehicle(self, plate: str) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM vehicles WHERE plate = ?", (plate,)).rowcount > 0

    def vehicles(self) -> list[Vehicle]:
        with self._lock:
            rows = self._db.execute("SELECT plate, name, grp FROM vehicles ORDER BY grp, name").fetchall()
        return [Vehicle(*row) for row in rows]

    def add_passage(self, passage: Passage) -> None:
        p = passage
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)",
                (p.id, p.camera_id, p.seen_at, p.plate, p.confidence, p.readings),
            )

    def passages(
        self,
        since: float | None = None,
        until: float | None = None,
        camera_id: str | None = None,
        plate: str | None = None,
    ) -> list[Passage]:
        query = "SELECT camera_id, seen_at, plate, confidence, readings, id FROM passages WHERE 1"
        values: list[float | str] = []
        for clause, value in (("seen_at >= ?", since), ("seen_at < ?", until), ("camera_id = ?", camera_id)):
            if value is not None:
                query += f" AND {clause}"
                values.append(value)
        with self._lock:
            rows = self._db.execute(query + " ORDER BY seen_at", values).fetchall()
        found = [Passage(*row) for row in rows]
        return found if plate is None else [p for p in found if contains(p.plate, plate)]

    def purge(self, before: float) -> int:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM passages WHERE seen_at < ?", (before,)).rowcount

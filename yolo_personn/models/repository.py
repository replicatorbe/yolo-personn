"""Base SQLite : véhicules connus, plaques, photos de passage, événements et zones."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from yolo_personn.models.domain import Category, PresenceEvent, Sighting
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.parking import SpotChange, SpotState
from yolo_personn.models.plates import Passage, Vehicle, compatible, contains
from yolo_personn.models.traffic import StreetPass

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles (plate TEXT PRIMARY KEY, name TEXT NOT NULL, grp TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, seen_at REAL NOT NULL,
    plate TEXT NOT NULL, confidence REAL NOT NULL, readings INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_seen_at ON passages (seen_at);
CREATE TABLE IF NOT EXISTS sightings (
    id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, category TEXT NOT NULL, label TEXT NOT NULL,
    confidence REAL NOT NULL, started_at REAL NOT NULL, ended_at REAL NOT NULL,
    photo TEXT, passage_id TEXT
);
CREATE INDEX IF NOT EXISTS sightings_started_at ON sightings (started_at);
CREATE INDEX IF NOT EXISTS sightings_passage ON sightings (passage_id);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, category TEXT NOT NULL, label TEXT NOT NULL,
    confidence REAL NOT NULL, started_at REAL NOT NULL, ended_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_started_at ON events (started_at);
CREATE TABLE IF NOT EXISTS spot_changes (
    camera_id TEXT NOT NULL, name TEXT NOT NULL, occupied INTEGER NOT NULL, at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS spot_changes_at ON spot_changes (at);
CREATE TABLE IF NOT EXISTS spot_states (
    camera_id TEXT NOT NULL, spot_id TEXT NOT NULL, occupied INTEGER NOT NULL, since REAL,
    vehicle TEXT, usual INTEGER, seen REAL NOT NULL, PRIMARY KEY (camera_id, spot_id)
);
CREATE TABLE IF NOT EXISTS traffic (
    camera_id TEXT NOT NULL, at REAL NOT NULL, direction TEXT NOT NULL, kind TEXT, color TEXT
);
CREATE INDEX IF NOT EXISTS traffic_at ON traffic (at);
CREATE TABLE IF NOT EXISTS zones (camera_id TEXT PRIMARY KEY, polygons TEXT NOT NULL);
"""

# Photos, avec leur plaque éventuelle, puis plaques lues sans photo
VISITS = """
SELECT at, camera_id, label, photo_id, plate, confidence, until FROM (
    SELECT s.category AS category, s.started_at AS at, s.camera_id AS camera_id, s.label AS label,
           CASE WHEN s.photo IS NULL THEN NULL ELSE s.id END AS photo_id,
           p.plate AS plate, p.confidence AS confidence, s.ended_at AS until
    FROM sightings s LEFT JOIN passages p ON p.id = s.passage_id
    UNION ALL
    SELECT 'vehicle', p.seen_at, p.camera_id, NULL, NULL, p.plate, p.confidence, p.seen_at FROM passages p
    WHERE NOT EXISTS (SELECT 1 FROM sightings s WHERE s.passage_id = p.id)
) WHERE 1
"""


@dataclass(frozen=True, slots=True)
class Visit:
    """Ligne de l'historique : une photo, une plaque, ou les deux."""

    at: float
    camera_id: str
    label: str | None
    photo_id: str | None
    plate: str | None
    confidence: float | None
    until: float
    vehicle: Vehicle | None = None


@dataclass(frozen=True, slots=True)
class SavedSpot:
    """Dernier état connu d'une place, pour reprendre après un arrêt."""

    occupied: bool
    since: float | None
    vehicle: str | None
    usual: bool | None
    seen: float


def identify(plate: str, vehicles: list[Vehicle]) -> Vehicle | None:
    """Véhicule connu correspondant ; None si une lecture partielle en désigne plusieurs."""
    exact = [v for v in vehicles if v.plate == plate]
    matches = exact or [v for v in vehicles if compatible(v.plate, plate)]
    return matches[0] if len(matches) == 1 else None


def _plate_contains(plate: str | None, query: str) -> bool:
    return plate is not None and contains(plate, query)


class Repository:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            # données personnelles : lisibles par le seul propriétaire, dès la création
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            path.chmod(0o600)
        self._failing = False
        self._lock = threading.Lock()  # une connexion partagée par les threads
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._db.create_function("plate_contains", 2, _plate_contains, deterministic=True)
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _write(self, sql: str, values: tuple = ()) -> int:
        with self._lock, self._db:
            return self._db.execute(sql, values).rowcount

    def _note(self, sql: str, values: tuple) -> None:
        """Écrit l'historique. Son échec (disque plein) est journalisé, sans gêner la surveillance."""
        try:
            self._write(sql, values)
            self._failing = False
        except sqlite3.Error as exc:
            if not self._failing:
                log.error("historique non enregistré (%s)", type(exc).__name__)
            self._failing = True

    def _read(self, sql: str, values: list | tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    # --- véhicules connus

    def save_vehicle(self, vehicle: Vehicle) -> None:
        self._write(
            "INSERT OR REPLACE INTO vehicles VALUES (?, ?, ?)", (vehicle.plate, vehicle.name, vehicle.group)
        )

    def remove_vehicle(self, plate: str) -> bool:
        return self._write("DELETE FROM vehicles WHERE plate = ?", (plate,)) > 0

    def vehicles(self) -> list[Vehicle]:
        return [Vehicle(*r) for r in self._read("SELECT plate, name, grp FROM vehicles ORDER BY grp, name")]

    # --- historique

    def add_passage(self, p: Passage) -> None:
        self._note(
            "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)",
            (p.id, p.camera_id, p.seen_at, p.plate, p.confidence, p.readings),
        )

    def add_sighting(self, s: Sighting) -> None:
        self._note(
            "INSERT INTO sightings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                s.id, s.camera_id, s.category, s.label, s.confidence,
                s.started_at, s.ended_at, s.photo, s.passage_id,
            ),
        )  # fmt: skip

    def add_event(self, e: PresenceEvent) -> None:
        self._note(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            (e.id, e.camera_id, e.category, e.label, e.confidence, e.started_at, e.ended_at),
        )

    def add_spot_change(self, c: SpotChange) -> None:
        self._note("INSERT INTO spot_changes VALUES (?, ?, ?, ?)", (c.camera_id, c.name, c.occupied, c.at))

    def spot_changes(
        self, since: float | None = None, until: float | None = None, camera_id: str | None = None
    ) -> list[SpotChange]:
        sql, values = "SELECT * FROM spot_changes WHERE 1", []
        for clause, value in (("at >= ?", since), ("at < ?", until), ("camera_id = ?", camera_id)):
            if value is not None:
                sql += f" AND {clause}"
                values.append(value)
        rows = self._read(sql + " ORDER BY at", values)
        return [SpotChange(camera, name, bool(occupied), at) for camera, name, occupied, at in rows]

    def rename_arrival(self, camera_id: str, at: float, old: str, new: str) -> None:
        """Véhicule identifié après son arrivée."""
        self._note(
            "UPDATE spot_changes SET name = ? WHERE camera_id = ? AND at = ? AND name = ? AND occupied = 1",
            (new, camera_id, at, old),
        )

    def add_street_pass(self, p: StreetPass) -> None:
        self._note(
            "INSERT INTO traffic VALUES (?, ?, ?, ?, ?)", (p.camera_id, p.at, p.direction, p.kind, p.color)
        )

    def count_traffic(self, since: float) -> dict[str, int]:
        rows = self._read("SELECT direction, COUNT(*) FROM traffic WHERE at >= ? GROUP BY 1", (since,))
        return {"up": 0, "down": 0, **dict(rows)}

    def save_spot(self, camera_id: str, s: SpotState, seen: float) -> None:
        self._note(
            "INSERT OR REPLACE INTO spot_states VALUES (?, ?, ?, ?, ?, ?, ?)",
            (camera_id, s.spot_id, s.occupied, s.since, s.vehicle, s.usual, seen),
        )

    def spot(self, camera_id: str, spot_id: str) -> SavedSpot | None:
        columns = "occupied, since, vehicle, usual, seen"
        sql = f"SELECT {columns} FROM spot_states WHERE camera_id = ? AND spot_id = ?"
        rows = self._read(sql, (camera_id, spot_id))
        if not rows:
            return None
        occupied, since, vehicle, usual, seen = rows[0]
        return SavedSpot(bool(occupied), since, vehicle, None if usual is None else bool(usual), seen)

    def photo(self, sighting_id: str) -> str | None:
        rows = self._read("SELECT photo FROM sightings WHERE id = ?", (sighting_id,))
        return rows[0][0] if rows else None

    def visits(
        self,
        since: float | None = None,
        until: float | None = None,
        camera_id: str | None = None,
        plate: str | None = None,
        unknown: bool = False,
        limit: int | None = None,
        offset: int = 0,
        newest_first: bool = False,
        category: str | None = None,
    ) -> list[Visit]:
        """`unknown` : seulement les passages qui ne correspondent à aucun véhicule enregistré."""
        sql, values = VISITS, []
        if unknown:
            category = category or Category.VEHICLE  # une personne n'est pas un véhicule « non enregistré »
        for clause, value in (
            ("at >= ?", since),
            ("at < ?", until),
            ("camera_id = ?", camera_id),
            ("category = ?", category),
            ("plate_contains(plate, ?)", plate),
        ):
            if value is not None:
                sql += f" AND {clause}"
                values.append(value)
        known = self.vehicles()
        sql += " ORDER BY at DESC" if newest_first else " ORDER BY at"
        if limit is not None and not unknown:
            sql += " LIMIT ? OFFSET ?"
            values += [limit, offset]
        visits = [Visit(*row, identify(row[4], known) if row[4] else None) for row in self._read(sql, values)]
        if unknown:
            visits = [v for v in visits if v.vehicle is None]
            visits = visits[offset:] if limit is None else visits[offset : offset + limit]
        return visits

    def events(
        self, camera_id: str | None = None, category: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PresenceEvent]:
        sql, values = "SELECT * FROM events WHERE 1", []
        for column, value in (("camera_id", camera_id), ("category", category)):
            if value:
                sql += f" AND {column} = ?"
                values.append(value)
        rows = self._read(sql + " ORDER BY started_at DESC LIMIT ? OFFSET ?", [*values, limit, offset])
        return [
            PresenceEvent(camera, Category(cat), label, confidence, start, end, end, id)
            for id, camera, cat, label, confidence, start, end in rows
        ]

    # --- conservation

    def purge_passages(self, before: float) -> int:
        return self._write("DELETE FROM passages WHERE seen_at < ?", (before,))

    def expired_photos(self, before: float) -> list[str]:
        sql = "SELECT photo FROM sightings WHERE started_at < ? AND photo IS NOT NULL"
        return [row[0] for row in self._read(sql, (before,))]

    def purge_history(self, before: float) -> int:
        return sum(
            self._write(f"DELETE FROM {table} WHERE {column} < ?", (before,))
            for table, column in (
                ("sightings", "started_at"),
                ("events", "started_at"),
                ("spot_changes", "at"),
                ("traffic", "at"),
            )
        )

    # --- zones tracées dans l'interface

    def zones(self, camera_id: str) -> ZoneFilter | None:
        rows = self._read("SELECT polygons FROM zones WHERE camera_id = ?", (camera_id,))
        if not rows:
            return None
        data = json.loads(rows[0][0])
        return ZoneFilter(data["include"], data["exclude"])

    def save_zones(self, camera_id: str, zones: ZoneFilter) -> None:
        polygons = json.dumps({"include": zones.include, "exclude": zones.exclude})
        self._write("INSERT OR REPLACE INTO zones VALUES (?, ?)", (camera_id, polygons))

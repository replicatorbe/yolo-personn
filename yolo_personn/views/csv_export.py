"""Export de l'historique, lisible par un tableur français."""

from __future__ import annotations

import csv
from datetime import datetime
from typing import TextIO

from yolo_personn.models.repository import Visit
from yolo_personn.views.labels import label_fr


def _cell(text: str) -> str:
    # un tableur exécuterait un texte commençant ainsi comme une formule
    return f"'{text}" if text[:1] in ("=", "+", "-", "@", "\t") else text


def write_visits(file: TextIO, visits: list[Visit]) -> None:
    writer = csv.writer(file, delimiter=";")
    writer.writerow(("date", "camera", "type", "plaque", "nom", "groupe", "confiance"))
    for v in visits:
        writer.writerow(
            (
                datetime.fromtimestamp(v.at).isoformat(sep=" ", timespec="seconds"),
                v.camera_id,
                label_fr(v.label),
                v.plate or "",
                _cell(v.vehicle.name) if v.vehicle else "",
                _cell(v.vehicle.group) if v.vehicle else "",
                f"{v.confidence:.2f}" if v.confidence is not None else "",
            )
        )

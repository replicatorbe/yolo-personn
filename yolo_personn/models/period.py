"""Bornes d'une recherche saisies en texte : 2026-01-31 ou 2026-01-31T18:30."""

from __future__ import annotations

from datetime import datetime, timedelta


def parse_start(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def parse_end(text: str) -> float:
    end = datetime.fromisoformat(text)
    # une date seule désigne la journée entière
    return (end + timedelta(days=1) if len(text) == 10 else end).timestamp()

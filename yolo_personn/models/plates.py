"""Plaques : nettoyage, vote sur plusieurs lectures et comparaison. « ? » marque un caractère incertain."""

from __future__ import annotations

import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from yolo_personn.models.domain import Box

UNKNOWN = "?"
# Confusions courantes de l'OCR, corrigées seulement quand le format impose une lettre ou un chiffre
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
TO_DIGIT = {letter: digit for digit, letter in TO_LETTER.items()} | {"Q": "0", "D": "0"}
MIN_LENGTH = 4
MIN_READINGS = 3
MIN_SHARE = 0.8  # part des lectures d'accord sur un caractère
MIN_CONFIDENCE = 0.9  # confiance moyenne de l'OCR sur ce caractère
MAX_UNCERTAIN = 2


@dataclass(frozen=True, slots=True)
class PlateReading:
    """Lecture d'une seule image."""

    text: str
    confidences: tuple[float, ...]
    width: float
    box: Box | None = None  # position dans l'image lue


@dataclass(frozen=True, slots=True)
class PlateVote:
    plate: str
    confidence: float
    readings: int

    @property
    def complete(self) -> bool:
        return UNKNOWN not in self.plate


@dataclass(slots=True)
class Passage:
    camera_id: str
    seen_at: float
    plate: str
    confidence: float
    readings: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    track_id: int = 0  # objet suivi, pour relier la photo ; non enregistré

    @property
    def complete(self) -> bool:
        return UNKNOWN not in self.plate


@dataclass(frozen=True, slots=True)
class Vehicle:
    plate: str
    name: str
    group: str = ""


def clean(text: str) -> str:
    return re.sub(r"[^0-9A-Z?]", "", text.upper())


def _fits(char: str, kind: str) -> bool:
    if kind == "L":
        return char.isalpha()
    return char.isdigit() and (kind == "D" or char != "0")


def normalize(text: str, fmt: str | None) -> str:
    """Corrige les confusions lettre/chiffre d'un texte qui a la longueur du format."""
    if fmt is None or len(text) != len(fmt):
        return text
    table = {"L": TO_LETTER, "D": TO_DIGIT, "N": TO_DIGIT}
    return "".join(c if _fits(c, k) else table[k].get(c, c) for c, k in zip(text, fmt, strict=True))


def _matches_format(text: str, fmt: str) -> bool:
    return len(text) == len(fmt) and all(_fits(c, k) for c, k in zip(text, fmt, strict=True))


def _distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _main_group(readings: list[PlateReading]) -> list[PlateReading]:
    """Écarte la plaque d'un autre véhicule passé dans le même cadre."""
    groups: list[tuple[str, list[PlateReading]]] = []
    for text, _ in Counter(r.text for r in readings).most_common():
        same = [r for r in readings if r.text == text]
        for center, members in groups:
            if _distance(text, center) <= 2:
                members.extend(same)
                break
        else:
            groups.append((text, same))
    return max((members for _, members in groups), key=len, default=[])


def _pick_format(texts: list[str], formats: list[str]) -> str | None:
    def score(fmt: str) -> tuple[int, int]:
        return sum(_matches_format(normalize(t, fmt), fmt) for t in texts), sum(
            _matches_format(t, fmt) for t in texts
        )

    best = max(formats, key=score, default=None)
    return best if best is not None and score(best)[0] * 2 > len(texts) else None


def vote(readings: list[PlateReading], formats: list[str]) -> PlateVote | None:
    """Les lectures nettes décident ; sinon (phares, mouvement, désaccord), toutes sont comptées."""
    sharp = [r for r in readings if r.confidences and min(r.confidences) >= MIN_CONFIDENCE]
    result = _vote(sharp, formats)
    return result if result is not None and result.complete else _vote(readings, formats)


def _vote(readings: list[PlateReading], formats: list[str]) -> PlateVote | None:
    """Plaque retenue caractère par caractère ; None si les lectures ne permettent rien d'utile."""
    group = _main_group([r for r in readings if len(r.text) >= MIN_LENGTH])
    if not group:
        return None
    length = Counter(len(r.text) for r in group).most_common(1)[0][0]
    group = [r for r in group if len(r.text) == length]
    if len(group) < MIN_READINGS:
        return None
    fmt = _pick_format([r.text for r in group], formats)
    texts = [normalize(r.text, fmt) for r in group]
    plate, confidences = "", []
    for i in range(length):
        votes: dict[str, list[float]] = defaultdict(list)
        for text, reading in zip(texts, group, strict=True):
            votes[text[i]].append(reading.confidences[i])
        char, scores = max(votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
        mean = sum(scores) / len(scores)
        if len(scores) / len(group) >= MIN_SHARE and mean >= MIN_CONFIDENCE:
            plate += char
            confidences.append(mean)
        else:
            plate += UNKNOWN
    if plate.count(UNKNOWN) > MAX_UNCERTAIN:
        return None
    return PlateVote(plate, min(confidences), len(group))


def compatible(a: str, b: str) -> bool:
    """Même longueur et aucun caractère sûr en désaccord."""
    return len(a) == len(b) and all(x == y or UNKNOWN in (x, y) for x, y in zip(a, b, strict=True))


def contains(plate: str, query: str) -> bool:
    """Recherche d'un morceau de plaque, « ? » valant n'importe quel caractère des deux côtés."""
    size = len(query)
    return any(compatible(plate[i : i + size], query) for i in range(len(plate) - size + 1))

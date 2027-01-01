"""L'animal de la maison, appris sur ses photos.

Vu de dos ou du dessus, les détecteurs le prennent pour quelqu'un.

Une règle linéaire sur la signature de l'image suffit, et s'apprend en une seconde. Elle ne reconnaît que
l'animal et les lieux des photos : elle reste chez l'utilisateur, avec ses données.
"""

from __future__ import annotations

import logging
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from yolo_personn.models.domain import Box

log = logging.getLogger(__name__)
SURE = 0.05  # de -1 (quelqu'un) à 1 (l'animal)
RIDGE = 0.01
SCALE = 10.0  # les signatures diffèrent peu entre elles
FOLDS = 5
INSIDE = 0.1  # bords ignorés : quelqu'un qui caresse l'animal l'a dans son cadre


class Encoder(Protocol):
    def encode(self, image: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class PetModel:
    mean: np.ndarray
    weights: np.ndarray
    bias: float

    def score(self, vectors: np.ndarray) -> np.ndarray:
        return (vectors - self.mean) @ self.weights * SCALE + self.bias

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with open(partial, "wb") as file:
            np.savez(file, mean=self.mean, weights=self.weights, bias=self.bias)
        os.replace(partial, path)

    @classmethod
    def load(cls, path: Path) -> PetModel:
        with np.load(path, allow_pickle=False) as data:
            return cls(data["mean"], data["weights"], float(data["bias"]))


def learn(pet: np.ndarray, people: np.ndarray) -> PetModel:
    """Moindres carrés régularisés ; les deux groupes pèsent autant, quel que soit leur nombre de photos."""
    vectors = np.concatenate([pet, people]).astype(np.float64)
    target = np.concatenate([np.ones(len(pet)), -np.ones(len(people))])
    weight = np.concatenate([np.full(len(pet), 1 / len(pet)), np.full(len(people), 1 / len(people))])
    mean = vectors.mean(0)
    inputs = np.c_[(vectors - mean) * SCALE, np.ones(len(vectors))]
    weighted = inputs * weight[:, None]
    ridge = RIDGE * weight.sum() * np.eye(inputs.shape[1])
    solution = np.linalg.solve(inputs.T @ weighted + ridge, weighted.T @ target)
    return PetModel(mean.astype(np.float32), solution[:-1].astype(np.float32), float(solution[-1]))


def rehearse(pet: np.ndarray, people: np.ndarray) -> tuple[int, int]:
    """Photos de l'animal reconnues, et de gens pris pour lui, chacune jugée sans avoir servi à apprendre."""
    found = mistaken = 0
    for part in range(FOLDS):
        # par blocs : des photos qui se suivent se ressemblent trop pour juger l'une par l'autre
        mine, theirs = (np.arange(len(v)) * FOLDS // len(v) == part for v in (pet, people))
        model = learn(pet[~mine], people[~theirs])
        found += int((model.score(pet[mine]) > SURE).sum())
        mistaken += int((model.score(people[theirs]) > SURE).sum())
    return found, mistaken


class PetCheck:
    def __init__(self, encoder: Encoder, model: PetModel):
        self._encoder, self._model = encoder, model

    def is_pet(self, image: np.ndarray, box: Box) -> bool:
        """Faux dans le doute, ou si l'avis est impossible."""
        dx, dy = (box.x2 - box.x1) * INSIDE, (box.y2 - box.y1) * INSIDE
        x1, y1, x2, y2 = (max(0, int(v)) for v in (box.x1 + dx, box.y1 + dy, box.x2 - dx, box.y2 - dy))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        try:
            return float(self._model.score(self._encoder.encode(crop))) > SURE
        except Exception:
            log.exception("avis sur l'animal impossible, la personne est gardée")
            return False


def make_pet_check(encoder: Encoder | None, path: str) -> PetCheck | None:
    """Sans modèle appris, rien n'est écarté : mieux vaut une fausse personne qu'une vraie ignorée."""
    if encoder is None:
        return None
    try:
        return PetCheck(encoder, PetModel.load(Path(path)))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        log.warning("animal de la maison non appris (%s) : voir « learn-pet »", type(exc).__name__)
        return None

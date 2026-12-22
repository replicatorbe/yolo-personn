"""Chargement de la configuration YAML ; les secrets viennent de l'environnement."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from yolo_personn.models.domain import Category

VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
Fraction = Annotated[float, Field(ge=0, le=1)]


class ConfigError(Exception):
    """Configuration absente ou invalide. Le message ne contient jamais de valeur."""


class Model(BaseModel):
    # hide_input_in_errors : une erreur de validation ne doit pas afficher un mot de passe
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class DiscoveryConfig(Model):
    enabled: bool = False
    prefix: str = "homeassistant"


class MqttConfig(Model):
    host: str = Field(min_length=1)
    port: int = 1883
    username: str | None = None
    password: SecretStr | None = None
    base_topic: str = Field("yolo-personn", pattern=r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$")
    discovery: DiscoveryConfig = DiscoveryConfig()

    @field_validator("username", "password", mode="before")
    @classmethod
    def _empty_is_none(cls, value: Any) -> Any:
        return value or None


class DetectorConfig(Model):
    model: str = "models/yolo26n.pt"
    device: str = "auto"
    imgsz: int = Field(640, ge=160)


class ZonesConfig(Model):
    include: list[Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3)]] = []
    exclude: list[Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3)]] = []


class PlatesConfig(Model):
    """Lecture des plaques : ne concerne que les caméras qui l'activent (`plates: true`)."""

    database: Path = Path("data/plates.db")
    retention_days: float = Field(30, ge=0)  # 0 : sans limite
    min_width: float = Field(60, ge=20)
    formats: list[Annotated[str, Field(pattern=r"^[LDN]{4,10}$")]] = []
    detector_model: str = "yolo-v9-s-608-license-plate-end2end"
    ocr_model: str = "cct-s-v2-global-model"


class CameraSettings(Model):
    fps: float = Field(4, gt=0, le=30)
    min_hits: int = Field(3, ge=1)
    clear_s: float = Field(10, gt=0)
    rest_after_s: float = Field(120, gt=0)
    aspect: str | None = Field(None, pattern=r"^[1-9]\d*:[1-9]\d*$")
    confidence: dict[Category, Fraction] = Field(
        default={Category.PERSON: 0.45, Category.ANIMAL: 0.45, Category.VEHICLE: 0.45}, min_length=1
    )

    @property
    def aspect_ratio(self) -> float | None:
        if self.aspect is None:
            return None
        w, h = self.aspect.split(":")
        return int(w) / int(h)


class CameraConfig(CameraSettings):
    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    name: str
    url: str = Field(repr=False, min_length=1)
    enabled: bool = True
    plates: bool = False
    zones: ZonesConfig = ZonesConfig()


class Config(Model):
    mqtt: MqttConfig
    detector: DetectorConfig = DetectorConfig()
    plates: PlatesConfig = PlatesConfig()
    defaults: CameraSettings = CameraSettings()
    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _apply_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("cameras"), list):
            defaults = data.get("defaults") or {}
            cameras = [{**defaults, **c} if isinstance(c, dict) else c for c in data["cameras"]]
            return {**data, "defaults": defaults, "cameras": cameras}
        return data

    @model_validator(mode="after")
    def _unique_ids(self) -> Config:
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("deux caméras ont le même identifiant")
        if not any(c.enabled for c in self.cameras):
            raise ValueError("aucune caméra activée")
        if any(c.plates and Category.VEHICLE not in c.confidence for c in self.cameras):
            raise ValueError("une caméra « plates » doit détecter la catégorie vehicle")
        return self


def _expand(node: Any, key: str = "") -> Any:
    if isinstance(node, dict):
        return {k: _expand(v, str(k)) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v, key) for v in node]
    if not isinstance(node, str):
        return node

    def value(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ConfigError(f"variable d'environnement absente : {name}")
        # dans une URL, un mot de passe peut contenir @, : ou /
        return quote(os.environ[name], safe="") if key == "url" else os.environ[name]

    return VARIABLE.sub(value, node)


def load_config(path: Path) -> Config:
    load_dotenv(Path(".env"))
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"fichier absent : {path} (copier config/config.example.yaml)") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f", ligne {mark.line + 1}" if mark else ""
        raise ConfigError(f"YAML illisible : {path}{where}") from None
    try:
        return Config.model_validate(_expand(raw))
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'racine'} : {e['msg']}" for e in exc.errors())
        raise ConfigError(f"configuration invalide : {details}") from None

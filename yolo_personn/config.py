"""Chargement de la configuration YAML ; les secrets viennent de l'environnement."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal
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

from yolo_personn.models.alerts import AlertRule
from yolo_personn.models.domain import Category

VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
Fraction = Annotated[float, Field(ge=0, le=1)]


Polygons = list[Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3)]]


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
    alert_photo: bool = False  # joint à chaque alerte l'image de la caméra : le broker la voit passer

    @field_validator("username", "password", mode="before")
    @classmethod
    def _empty_is_none(cls, value: Any) -> Any:
        return value or None


class DetectorConfig(Model):
    model: str = "models/yolo26n.pt"
    device: str = "auto"
    imgsz: int = Field(640, ge=160)
    check_model: str = "models/yolo26m.pt"  # chargé seulement si une caméra demande un second avis
    look_model: str = "models/clip-vit-b32-vision-int8.onnx"  # si une caméra demande traffic ou check_pet
    pet_model: str = "data/animal.npz"  # appris par la commande learn-pet


class ZonesConfig(Model):
    include: list[Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3)]] = []
    exclude: list[Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3)]] = []


class PlatesConfig(Model):
    """Lecture des plaques : ne concerne que les caméras qui l'activent (`plates: true`)."""

    retention_days: float = Field(30, ge=0)  # 0 : sans limite
    min_width: float = Field(60, ge=20)
    formats: list[Annotated[str, Field(pattern=r"^[LDN]{4,10}$")]] = []
    detector_model: str = "yolo-v9-s-608-license-plate-end2end"
    ocr_model: str = "cct-s-v2-global-model"


class StorageConfig(Model):
    database: Path = Path("data/yolo-personn.db")
    photos: Path = Path("data/photos")
    retention_days: float = Field(30, ge=0)  # photos et événements ; 0 : sans limite


class WebConfig(Model):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(8080, ge=1, le=65535)
    username: str = "admin"
    password: SecretStr | None = None

    @field_validator("password", mode="before")
    @classmethod
    def _empty_is_none(cls, value: Any) -> Any:
        return value or None

    @property
    def local_only(self) -> bool:
        return self.host in ("127.0.0.1", "::1", "localhost")

    @model_validator(mode="after")
    def _password_on_network(self) -> WebConfig:
        if self.enabled and not self.local_only and self.password is None:
            raise ValueError("un mot de passe est obligatoire si l'interface n'écoute pas sur 127.0.0.1")
        return self


class CameraSettings(Model):
    fps: float = Field(4, gt=0, le=30)
    min_hits: int = Field(3, ge=1)
    clear_s: float = Field(10, gt=0)
    rest_after_s: float = Field(120, gt=0)
    photos: list[Category] = []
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


def _check_box(box: tuple[float, float, float, float]) -> None:
    x1, y1, x2, y2 = box
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        raise ValueError("box : attendu [gauche, haut, droite, bas]")


class SpotConfig(Model):
    """Place de parking : zone posée sur le toit ou le capot de la voiture garée."""

    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    name: str
    box: tuple[Fraction, Fraction, Fraction, Fraction]  # gauche, haut, droite, bas
    threshold: float = Field(0.05, gt=0)  # grain au-dessus duquel la place est vide
    infrared_threshold: float | None = Field(None, gt=0)  # idem quand la caméra passe en noir et blanc
    infrared_box: tuple[Fraction, Fraction, Fraction, Fraction] | None = None  # zone de nuit, si autre
    # sol voisin jamais couvert, pour voir un départ quand le soleil voile l'objectif
    ground: tuple[Fraction, Fraction, Fraction, Fraction] | None = None
    plate: str = ""  # voiture habituelle : garée, elle n'est plus comptée comme un passage
    # caméras du chemin : si aucune n'a vu de voiture, ce n'est sans doute que de la pluie sur l'objectif
    seen_by: list[str] = []
    # avant un départ, le modèle précis vérifie qu'aucune voiture n'est là : mouillée, elle a le grain du sol
    check_car: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> SpotConfig:
        _check_box(self.box)
        for box in (self.ground, self.infrared_box):
            if box is not None:
                _check_box(box)
        if self.infrared_box is not None and self.infrared_threshold is None:
            raise ValueError("infrared_box demande infrared_threshold")
        return self


class TrafficConfig(Model):
    """Véhicules qui passent dans la rue."""

    approaching: Literal["up", "down"]  # un véhicule vu de face, qui s'approche : il monte ou il descend


class GateVehicleConfig(Model):
    """Véhicules qui se garent devant le portail."""

    zone: Polygons = Field(min_length=1)  # le sol où ils se garent, sans la route ni l'intérieur
    wait_s: float = Field(8, gt=0)


class EntranceConfig(Model):
    """Voitures qui entrent ou sortent par le portail."""

    zone: Polygons = Field(min_length=1)  # juste derrière le portail, là où aucune voiture de la rue ne va


class ObjectConfig(Model):
    """Objet connu à surveiller, une remorque par exemple : à sa place ou non."""

    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    name: str
    references: list[Path] = Field(min_length=1)  # images de la caméra avec l'objet : jour, nuit, soleil
    # parties fixes et rigides, jamais le contenu
    parts: list[tuple[Fraction, Fraction, Fraction, Fraction]] = Field(min_length=3)
    landmark: tuple[Fraction, Fraction, Fraction, Fraction]  # décor fixe : prouve que l'image est exploitable
    reach: float = Field(0.08, ge=0, le=0.3)  # décalage admis, en fraction de l'image

    @model_validator(mode="after")
    def _ordered(self) -> ObjectConfig:
        for box in (*self.parts, self.landmark):
            _check_box(box)
        return self


class AlertConfig(Model):
    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    name: str
    categories: list[Category] = Field([Category.PERSON], min_length=1)
    cameras: list[str] = []  # vide : toutes
    start: str = Field("00:00", alias="from", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(
        "00:00", alias="to", pattern=r"^([01]\d|2[0-3]):[0-5]\d$"
    )  # égal à from : toute la journée
    repeat_s: float = Field(300, ge=0)
    confirm: list[str] = []  # caméras où le modèle précis doit aussi voir la personne

    @field_validator("start", "end", mode="before")
    @classmethod
    def _yaml_time(cls, value: Any) -> Any:
        # sans guillemets, YAML lit 23:00 comme le nombre 1380
        return f"{value // 60:02d}:{value % 60:02d}" if type(value) is int else value

    def rule(self) -> AlertRule:
        start, end = (int(t[:2]) * 60 + int(t[3:]) for t in (self.start, self.end))
        return AlertRule(
            self.id,
            self.name,
            frozenset(self.categories),
            frozenset(self.cameras),
            start,
            end,
            self.repeat_s,
            frozenset(self.confirm),
        )


class PlateAreaConfig(Model):
    """Zone fixe où lire une plaque, redressée avant lecture."""

    box: tuple[Fraction, Fraction, Fraction, Fraction]  # gauche, haut, droite, bas
    # cadre plus serré où chercher la plaque : le reste de la voiture gêne le lecteur ; sinon, box
    read_box: tuple[Fraction, Fraction, Fraction, Fraction] | None = None
    rotate: Literal[0, 90, 180, 270] = 0  # sens horaire, pour remettre la plaque à l'horizontale
    squeeze: float = Field(1.0, ge=0.3, le=1)  # resserre une plaque étirée par une vue plongeante

    @model_validator(mode="after")
    def _ordered(self) -> PlateAreaConfig:
        for box in (self.box, self.read_box or self.box):
            _check_box(box)
        return self


class CameraConfig(CameraSettings):
    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    name: str
    url: str = Field(repr=False, min_length=1)
    enabled: bool = True
    plates: bool = False
    plate_area: PlateAreaConfig | None = None
    spots: list[SpotConfig] = []
    objects: list[ObjectConfig] = []
    traffic: TrafficConfig | None = None
    gate_vehicle: GateVehicleConfig | None = None
    entrance: EntranceConfig | None = None
    zones: ZonesConfig = ZonesConfig()
    # polygones ; sans aucun, la caméra ne voit que la propriété, sinon le reste de l'image est la rue
    property_zone: Polygons = []
    gate_zone: Polygons = []
    gate_wait_s: float = Field(4, gt=0)  # au-delà, quelqu'un attend devant le portail
    decor: list[
        tuple[Fraction, Fraction, Fraction, Fraction]
    ] = []  # statues : une « personne » dedans est ignorée
    check_animals: bool = False  # second avis sur les photos de personnes
    check_people: bool = False  # second avis avant d'annoncer une personne
    confirm_people: bool = False  # plus strict : annoncée seulement si le modèle précis la voit aussi
    confirm_score: float = Field(0.1, ge=0.05, le=0.9)  # confiance demandée au modèle précis
    check_pet: bool = False  # avec confirm_people : écarte aussi l'animal de la maison, appris par learn-pet
    steady_glare: bool = False  # reflets pris pour des personnes

    @model_validator(mode="before")
    @classmethod
    def _former_name(cls, data: Any) -> Any:
        if isinstance(data, dict) and "alert_zone" in data:
            if "property_zone" in data:
                raise ValueError("alert_zone est l'ancien nom de property_zone : garder un seul des deux")
            data = {**data, "property_zone": data["alert_zone"]}
            del data["alert_zone"]
        return data

    @model_validator(mode="after")
    def _pet_needs_confirm(self) -> CameraConfig:
        if self.check_pet and not self.confirm_people:
            raise ValueError("check_pet demande confirm_people")
        return self

    @model_validator(mode="after")
    def _decor_boxes(self) -> CameraConfig:
        for box in self.decor:
            _check_box(box)
        return self


class Config(Model):
    mqtt: MqttConfig
    detector: DetectorConfig = DetectorConfig()
    plates: PlatesConfig = PlatesConfig()
    storage: StorageConfig = StorageConfig()
    web: WebConfig = WebConfig()
    defaults: CameraSettings = CameraSettings()
    alerts: list[AlertConfig] = []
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
        if "house" in ids:
            raise ValueError("house est réservé à l'état de la maison")
        if unknown := {i for c in self.cameras for s in c.spots for i in s.seen_by} - set(ids):
            raise ValueError(f"seen_by cite une caméra inconnue : {', '.join(sorted(unknown))}")
        cars = [s.id for c in self.cameras for s in c.spots if s.plate]
        if len(cars) != len(set(cars)):
            raise ValueError("deux voitures suivies ont le même identifiant de place")
        places = [[p.id for p in (*c.spots, *c.objects)] for c in self.cameras]
        if any(len(set(p)) != len(p) for p in places):
            raise ValueError("deux places ou objets d'une caméra ont le même identifiant")
        objects = [o.id for c in self.cameras for o in c.objects]
        if len(set(objects)) != len(objects):
            raise ValueError("deux objets ont le même identifiant")
        if len({a.id for a in self.alerts}) != len(self.alerts):
            raise ValueError("deux alertes ont le même identifiant")
        if any({*a.cameras, *a.confirm} - set(ids) for a in self.alerts):
            raise ValueError("une alerte cite une caméra inconnue")
        if not any(c.enabled for c in self.cameras):
            raise ValueError("aucune caméra activée")
        if any(c.plate_area and not c.plates for c in self.cameras):
            raise ValueError("plate_area demande aussi plates: true")
        if any(c.plates and not c.plate_area and Category.VEHICLE not in c.confidence for c in self.cameras):
            raise ValueError("une caméra « plates » doit détecter la catégorie vehicle")
        if any(c.traffic and Category.VEHICLE not in c.confidence for c in self.cameras):
            raise ValueError("une caméra « traffic » doit détecter la catégorie vehicle")
        if sum(c.gate_vehicle is not None for c in self.cameras) > 1:
            raise ValueError("une seule caméra peut surveiller gate_vehicle")
        if any(c.entrance and Category.VEHICLE not in c.confidence for c in self.cameras):
            raise ValueError("une caméra « entrance » doit détecter la catégorie vehicle")
        if any(c.gate_vehicle and Category.VEHICLE not in c.confidence for c in self.cameras):
            raise ValueError("une caméra « gate_vehicle » doit détecter la catégorie vehicle")
        if any(c.gate_vehicle and not (c.gate_zone or c.property_zone) for c in self.cameras):
            raise ValueError("gate_vehicle demande gate_zone ou property_zone, pour savoir où est la rue")
        if any(c.traffic and not (c.gate_zone or c.property_zone) for c in self.cameras):
            raise ValueError("traffic demande gate_zone ou property_zone, pour savoir où est la rue")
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

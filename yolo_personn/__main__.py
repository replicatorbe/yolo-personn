"""Commandes : run, check, replay."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from datetime import datetime
from pathlib import Path

from yolo_personn.config import Config, ConfigError, load_config
from yolo_personn.models.domain import Category
from yolo_personn.models.period import parse_end, parse_start
from yolo_personn.models.plates import MIN_LENGTH, Vehicle, clean
from yolo_personn.models.repository import Repository
from yolo_personn.views.csv_export import write_visits
from yolo_personn.views.labels import label_fr

MIN_PHOTOS = 30


def _run(config: Config, args: argparse.Namespace) -> int:
    from yolo_personn.app import App

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    App(config, dry_run=args.dry_run).run(stop)
    # tout est clos et annoncé ; un thread vidéo peut encore attendre une caméra dans du code natif, et la
    # fermeture normale de l'interpréteur sous ses pieds provoque parfois un plantage
    logging.shutdown()
    sys.stdout.flush()
    os._exit(0)


def _check_camera(camera, results: dict[str, str | None]) -> None:
    from yolo_personn.services.video import LiveSource

    source = LiveSource(camera.id, camera.url)
    source.start()
    results[camera.id] = None
    for attempt, frame in enumerate(source.frames(2)):
        if frame is not None:
            height, width = frame.image.shape[:2]
            results[camera.id] = f"{width}x{height}"
            break
        if attempt >= 12:
            break
    source.stop()


def _check_broker(config: Config) -> bool:
    import paho.mqtt.client as mqtt

    accepted = threading.Event()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if config.mqtt.username:
        password = config.mqtt.password
        client.username_pw_set(config.mqtt.username, password.get_secret_value() if password else None)
    client.on_connect = lambda _c, _u, _f, reason, _p: None if reason.is_failure else accepted.set()
    try:
        client.connect(config.mqtt.host, config.mqtt.port)
    except OSError:
        return False
    client.loop_start()
    ok = accepted.wait(5)
    client.disconnect()
    client.loop_stop()
    return ok


def _check(config: Config, _args: argparse.Namespace) -> int:
    results: dict[str, str | None] = {}
    cameras = [c for c in config.cameras if c.enabled]
    threads = [threading.Thread(target=_check_camera, args=(c, results)) for c in cameras]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for camera in cameras:
        print(f"{camera.id:<20} {results.get(camera.id) or 'ÉCHEC'}")
    broker = _check_broker(config)
    print(f"{'broker MQTT':<20} {'ok' if broker else 'ÉCHEC'}")
    return 0 if broker and all(results.values()) else 1


def _replay(config: Config, args: argparse.Namespace) -> int:
    from yolo_personn.app import make_collectors, make_view
    from yolo_personn.controllers.camera_controller import CameraController
    from yolo_personn.services.detector import YoloDetector
    from yolo_personn.services.mqtt import ConsoleTransport
    from yolo_personn.services.video import FileSource

    camera = next((c for c in config.cameras if c.id == args.camera), None)
    if camera is None:
        raise ConfigError(f"caméra inconnue : {args.camera}")
    if not args.video.is_file():
        raise ConfigError(f"vidéo absente : {args.video}")
    detector = YoloDetector(config.detector.model, config.detector.device, config.detector.imgsz)
    source = FileSource(str(args.video))
    CameraController(
        camera,
        source,
        detector,
        ConsoleTransport(),
        make_view(config),
        Repository(config.storage.database),
        make_collectors(config, [camera]).get(camera.id),
        record=False,
    ).run()
    return 0


def _plate(text: str) -> str:
    plate = clean(text)
    if len(plate) < MIN_LENGTH or "?" in plate:
        raise argparse.ArgumentTypeError("plaque invalide")
    return plate


def _period(parse):
    def convert(text: str) -> float:
        try:
            return parse(text)
        except ValueError:
            raise argparse.ArgumentTypeError("attendu : 2026-01-31 ou 2026-01-31T18:30") from None

    return convert


def _vehicles(config: Config, args: argparse.Namespace) -> int:
    repository = Repository(config.storage.database)
    if args.operation == "add":
        repository.save_vehicle(Vehicle(args.plate, args.name, args.group))
    elif args.operation == "remove" and not repository.remove_vehicle(args.plate):
        print("Véhicule inconnu", file=sys.stderr)
        return 1
    for v in repository.vehicles():
        print(f"{v.plate:<10} {v.name:<20} {v.group}")
    return 0


def _passages(config: Config, args: argparse.Namespace) -> int:
    plate = clean(args.plate) if args.plate else None
    visits = Repository(config.storage.database).visits(
        args.since, args.until, args.camera, plate, unknown=args.unknown, category=args.category
    )
    if args.csv:
        # créé lisible par le seul propriétaire ; utf-8-sig : accents corrects dans un tableur
        descriptor = os.open(args.csv, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with open(descriptor, "w", newline="", encoding="utf-8-sig") as file:
            write_visits(file, visits)
        print(f"{len(visits)} passage(s) dans {args.csv}")
        return 0
    for v in visits:
        seen = datetime.fromtimestamp(v.at).isoformat(sep=" ", timespec="seconds")
        name = v.vehicle.name + (f" ({v.vehicle.group})" if v.vehicle.group else "") if v.vehicle else ""
        print(f"{seen}  {v.camera_id:<16} {label_fr(v.label):<10} {v.plate or '-':<10} {name}".rstrip())
    print(f"{len(visits)} passage(s)")
    return 0


def _learn_pet(config: Config, args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from yolo_personn.services.image_encoder import make_encoder
    from yolo_personn.services.pet_check import learn, rehearse

    encoder = make_encoder(config.detector.look_model)
    if encoder is None:
        raise ConfigError("modèle d'image indisponible : installer l'option « plates »")
    groups = []
    for folder in (args.pet, args.people):
        photos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        images = [image for p in photos if (image := cv2.imread(str(p))) is not None]
        if len(images) < MIN_PHOTOS:
            raise ConfigError(f"{folder} : {len(images)} photo(s), il en faut {MIN_PHOTOS} au moins")
        groups.append(np.array([encoder.encode(image) for image in images]))
    pet, people = groups
    found, mistaken = rehearse(pet, people)
    print(f"animal reconnu : {found} photo(s) sur {len(pet)}")
    print(f"gens pris pour lui : {mistaken} photo(s) sur {len(people)}")
    path = Path(config.detector.pet_model)
    learn(pet, people).save(path)
    print(f"appris dans {path} : ajouter « check_pet: true » aux caméras, puis relancer")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yolo-personn", description="Détection sur caméras, publiée en MQTT"
    )
    parser.add_argument("-c", "--config", type=Path, default=Path("config/config.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="surveiller les caméras")
    run.add_argument("--dry-run", action="store_true", help="afficher les messages sans les envoyer")
    run.set_defaults(action=_run)
    commands.add_parser("check", help="tester les caméras et le broker").set_defaults(action=_check)
    replay = commands.add_parser("replay", help="rejouer une vidéo avec les réglages d'une caméra")
    replay.add_argument("camera")
    replay.add_argument("video", type=Path)
    replay.set_defaults(action=_replay)

    vehicles = commands.add_parser("vehicles", help="véhicules connus").add_subparsers(
        dest="operation", required=True
    )
    add = vehicles.add_parser("add", help="ajouter ou renommer")
    add.add_argument("plate", type=_plate)
    add.add_argument("name")
    add.add_argument("--group", default="", help="famille, livreurs…")
    vehicles.add_parser("remove", help="retirer").add_argument("plate", type=_plate)
    vehicles.add_parser("list", help="lister")
    for operation in vehicles.choices.values():
        operation.set_defaults(action=_vehicles)

    passages = commands.add_parser("passages", help="chercher dans l'historique des passages")
    passages.add_argument(
        "--from", dest="since", type=_period(parse_start), help="début, ex. 2026-01-31T18:30"
    )
    passages.add_argument(
        "--to", dest="until", type=_period(parse_end), help="fin ; une date seule comprend toute la journée"
    )
    passages.add_argument("--plate", help="plaque ou morceau, « ? » pour un caractère inconnu")
    passages.add_argument("--camera")
    passages.add_argument("--category", choices=[str(c) for c in Category], help="seulement ce type")
    passages.add_argument("--unknown", action="store_true", help="seulement les véhicules non enregistrés")
    passages.add_argument("--csv", type=Path, help="exporter dans un fichier")
    passages.set_defaults(action=_passages)
    pet = commands.add_parser("learn-pet", help="apprendre à reconnaître l'animal de la maison")
    pet.add_argument("pet", type=Path, help="dossier de photos découpées de l'animal")
    pet.add_argument("people", type=Path, help="dossier de photos découpées de personnes")
    pet.set_defaults(action=_learn_pet)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return args.action(load_config(args.config), args)
    except ConfigError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

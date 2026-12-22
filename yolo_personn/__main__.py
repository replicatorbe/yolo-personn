"""Commandes : run, check, replay."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import signal
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

from yolo_personn.config import Config, ConfigError, load_config
from yolo_personn.models.plates import MIN_LENGTH, Vehicle, clean
from yolo_personn.models.repository import PlateRepository, identify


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
    repository = PlateRepository(config.plates.database) if camera.plates else None
    CameraController(
        camera,
        source,
        detector,
        ConsoleTransport(),
        make_view(config),
        make_collectors(config, [camera]).get(camera.id),
        repository,
        record=False,
    ).run()
    return 0


def _plate(text: str) -> str:
    plate = clean(text)
    if len(plate) < MIN_LENGTH or "?" in plate:
        raise argparse.ArgumentTypeError("plaque invalide")
    return plate


def _moment(text: str) -> datetime:
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("attendu : 2026-01-31 ou 2026-01-31T18:30") from None


def _vehicles(config: Config, args: argparse.Namespace) -> int:
    repository = PlateRepository(config.plates.database)
    if args.operation == "add":
        repository.save_vehicle(Vehicle(args.plate, args.name, args.group))
    elif args.operation == "remove" and not repository.remove_vehicle(args.plate):
        print("Véhicule inconnu", file=sys.stderr)
        return 1
    for v in repository.vehicles():
        print(f"{v.plate:<10} {v.name:<20} {v.group}")
    return 0


def _passages(config: Config, args: argparse.Namespace) -> int:
    until = args.until
    if until is not None and len(args.until_text) == 10:
        until += timedelta(days=1)  # une date seule désigne la journée entière
    repository = PlateRepository(config.plates.database)
    found = repository.passages(
        args.since.timestamp() if args.since else None,
        until.timestamp() if until else None,
        args.camera,
        clean(args.plate) if args.plate else None,
    )
    known = repository.vehicles()
    rows = []
    for p in found:
        vehicle = identify(p.plate, known)
        if args.unknown and vehicle:
            continue
        seen = datetime.fromtimestamp(p.seen_at).isoformat(sep=" ", timespec="seconds")
        name, group = (vehicle.name, vehicle.group) if vehicle else ("", "")
        rows.append((seen, p.camera_id, p.plate, name, group, f"{p.confidence:.2f}"))
    if args.csv:
        # créé lisible par le seul propriétaire ; utf-8-sig : accents corrects dans un tableur
        descriptor = os.open(args.csv, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with open(descriptor, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(("date", "camera", "plaque", "nom", "groupe", "confiance"))
            writer.writerows(rows)
        print(f"{len(rows)} passage(s) dans {args.csv}")
        return 0
    for seen, camera, plate, name, group, _ in rows:
        print(f"{seen}  {camera:<16} {plate:<10} {name} {f'({group})' if group else ''}".rstrip())
    print(f"{len(rows)} passage(s)")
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

    passages = commands.add_parser("passages", help="chercher dans l'historique des plaques")
    passages.add_argument("--from", dest="since", type=_moment, help="début, ex. 2026-01-31T18:30")
    passages.add_argument("--to", dest="until_text", help="fin ; une date seule comprend toute la journée")
    passages.add_argument("--plate", help="plaque ou morceau, « ? » pour un caractère inconnu")
    passages.add_argument("--camera")
    passages.add_argument("--unknown", action="store_true", help="seulement les véhicules non enregistrés")
    passages.add_argument("--csv", type=Path, help="exporter dans un fichier")
    passages.set_defaults(action=_passages)
    args = parser.parse_args(argv)
    if args.command == "passages":
        try:
            args.until = _moment(args.until_text) if args.until_text else None
        except argparse.ArgumentTypeError as exc:
            parser.error(f"--to : {exc}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return args.action(load_config(args.config), args)
    except ConfigError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

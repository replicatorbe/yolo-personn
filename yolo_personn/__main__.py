"""Commandes : run, check, replay."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from yolo_personn.config import Config, ConfigError, load_config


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
    from yolo_personn.app import make_view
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
    CameraController(camera, source, detector, ConsoleTransport(), make_view(config)).run()
    return 0


def main() -> int:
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
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return args.action(load_config(args.config), args)
    except ConfigError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

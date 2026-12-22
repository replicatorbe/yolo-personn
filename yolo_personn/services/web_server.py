"""Serveur web dans un thread : sa panne n'arrête pas la surveillance."""

from __future__ import annotations

import logging
import threading
import time

import uvicorn
from fastapi import FastAPI

log = logging.getLogger(__name__)


class WebServer:
    def __init__(self, app: FastAPI, host: str, port: int):
        self._address = f"http://{host}:{port}"
        # access_log : les adresses demandées contiennent des plaques recherchées
        config = uvicorn.Config(app, host=host, port=port, log_config=None, access_log=False)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._run, name="web", daemon=True)

    def _run(self) -> None:
        try:
            self._server.run()
        except SystemExit:  # uvicorn quitte ainsi quand le port est déjà pris
            pass
        except Exception:
            log.exception("interface web arrêtée")

    def start(self) -> None:
        self._thread.start()
        while self._thread.is_alive() and not self._server.started:
            time.sleep(0.05)
        if self._server.started:
            log.info("interface web : %s", self._address)
        else:
            log.error("interface web indisponible sur %s (port déjà utilisé ?)", self._address)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)

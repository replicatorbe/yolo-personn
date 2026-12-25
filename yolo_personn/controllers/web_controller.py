"""Routes de l'interface web."""

from __future__ import annotations

import base64
import io
import secrets
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security.utils import get_authorization_scheme_param
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from yolo_personn.config import WebConfig, ZonesConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.models.domain import Category
from yolo_personn.models.geometry import ZoneFilter
from yolo_personn.models.outings import Outing, group
from yolo_personn.models.period import parse_end, parse_start
from yolo_personn.models.plates import MIN_LENGTH, Vehicle, clean
from yolo_personn.models.repository import Repository
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.views.csv_export import write_visits
from yolo_personn.views.labels import label_fr

VIEWS = Path(__file__).parent.parent / "views"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PAGE = 48
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
    "form-action 'self'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}


def _authorized(request: Request, config: WebConfig) -> bool:
    if config.password is None:
        return True
    scheme, value = get_authorization_scheme_param(request.headers.get("authorization"))
    try:
        user, _, password = base64.b64decode(value).decode().partition(":")
    except ValueError:
        return False
    expected = config.password.get_secret_value()
    # les deux comparaisons sont toujours faites, en temps constant
    same_user = secrets.compare_digest(user.encode(), config.username.encode())
    same_password = secrets.compare_digest(password.encode(), expected.encode())
    return scheme.lower() == "basic" and same_user and same_password


def _refusal(request: Request, config: WebConfig) -> Response | None:
    if config.local_only and request.url.hostname not in LOOPBACK:
        # un site extérieur dont le nom pointerait vers 127.0.0.1 ne doit pas lire les pages
        return Response("Hôte refusé", 421)
    if not _authorized(request, config):
        return Response("Identification requise", 401, {"WWW-Authenticate": 'Basic realm="yolo-personn"'})
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        foreign = origin is not None and urlsplit(origin).netloc != request.headers.get("host")
        if foreign or request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return Response("Origine refusée", 403)
    return None


def _duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes} min {seconds:02d}" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d}"


def create_app(
    config: WebConfig, cameras: Mapping[str, CameraController], repository: Repository, store: PhotoStore
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=VIEWS / "static"), name="static")
    templates = Jinja2Templates(directory=VIEWS / "templates")
    names = {cid: c.config.name for cid, c in cameras.items()}
    templates.env.filters["moment"] = lambda ts: datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M:%S")
    templates.env.filters["clock"] = lambda ts: datetime.fromtimestamp(ts).strftime("%H:%M")
    templates.env.filters["duration"] = _duration
    templates.env.filters["fr"] = label_fr
    templates.env.globals.update(cameras=names, categories=[str(c) for c in Category])

    @app.middleware("http")
    async def protect(request: Request, call_next):
        response = _refusal(request, config) or await call_next(request)
        response.headers.update(HEADERS)
        return response

    def camera(camera_id: str) -> CameraController:
        if camera_id not in cameras:
            raise HTTPException(404, "Caméra inconnue")
        return cameras[camera_id]

    def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
        return templates.TemplateResponse(request, name, context, status_code=status)

    # --- direct

    @app.get("/")
    def live(request: Request):
        return page(request, "live.html", tab="live", events=repository.events(limit=12))

    @app.get("/api/live")
    def live_state():
        return {
            cid: {
                "online": c.online,
                "spots": [{"name": s.visitor or s.name, "occupied": s.occupied} for s in c.spots],
                "present": {str(k): label_fr(e.label) for k, e in dict(c.present).items()},
            }
            for cid, c in cameras.items()
        }

    @app.get("/cameras/{camera_id}/image.jpg")
    def image(camera_id: str):
        data = camera(camera_id).snapshot()
        if data is None:
            raise HTTPException(404, "Pas encore d'image")
        return Response(data, media_type="image/jpeg")

    # --- historique

    def search(params: Mapping[str, str]) -> dict:
        try:
            since = parse_start(params["du"]) if params.get("du") else None
            until = parse_end(params["au"]) if params.get("au") else None
        except (ValueError, OverflowError):
            raise HTTPException(400, "Date invalide") from None
        return {
            "since": since,
            "until": until,
            "camera_id": params.get("camera") or None,
            "plate": clean(params.get("plaque", "")) or None,
            "unknown": bool(params.get("inconnus")),
            "category": params.get("categorie") or None,
        }

    def paginate(rows: list, params: Mapping[str, str], number: int) -> dict:
        kept = {k: v for k, v in params.items() if k != "page" and v}
        return {
            "rows": rows[:PAGE],
            "query": urlencode(kept),
            "previous": urlencode({**kept, "page": number - 1}) if number > 1 else None,
            "next": urlencode({**kept, "page": number + 1}) if len(rows) > PAGE else None,
        }

    def page_number(params: Mapping[str, str]) -> int:
        text = params.get("page", "1")
        return max(1, int(text)) if text.isascii() and text.isdigit() and len(text) < 7 else 1

    @app.get("/passages")
    def visits(request: Request):
        params, number = request.query_params, page_number(request.query_params)
        filters, first = search(params), (number - 1) * PAGE
        if params.get("detail"):
            found = repository.visits(**filters, limit=PAGE + 1, offset=first, newest_first=True)
            rows = [Outing(v.at, v.until, [v]) for v in found]
        else:
            changes = []
            if not (filters["plate"] or filters["unknown"] or filters["category"]):
                changes = repository.spot_changes(filters["since"], filters["until"], filters["camera_id"])
            rows = group(repository.visits(**filters), changes)[first : first + PAGE + 1]
        return page(request, "passages.html", tab="passages", q=params, **paginate(rows, params, number))

    @app.get("/passages.csv")
    def visits_csv(request: Request):
        file = io.StringIO(newline="")
        write_visits(file, repository.visits(**search(request.query_params)))
        headers = {"Content-Disposition": 'attachment; filename="passages.csv"'}
        return Response(file.getvalue().encode("utf-8-sig"), media_type="text/csv", headers=headers)

    @app.get("/photos/{sighting_id}.jpg")
    def photo(sighting_id: str):
        # le chemin vient de la base, jamais de l'adresse demandée
        relative = repository.photo(sighting_id)
        if relative is None or not store.path(relative).is_file():
            raise HTTPException(404, "Photo absente")
        return FileResponse(store.path(relative), media_type="image/jpeg")

    @app.get("/evenements")
    def events(request: Request):
        params, number = request.query_params, page_number(request.query_params)
        rows = repository.events(
            params.get("camera"), params.get("categorie"), limit=PAGE + 1, offset=(number - 1) * PAGE
        )
        return page(request, "events.html", tab="events", q=params, **paginate(rows, params, number))

    # --- véhicules connus

    def vehicles_page(request: Request, status: int = 200, error: str = "", **form) -> HTMLResponse:
        rows = repository.vehicles()
        groups = sorted({v.group for v in rows if v.group} | {"famille", "livreurs"})
        return page(
            request, "vehicles.html", status, tab="vehicles", rows=rows, groups=groups, error=error, form=form
        )

    @app.get("/vehicules")
    def vehicles(request: Request, plaque: str = ""):
        return vehicles_page(request, plate=clean(plaque))

    @app.post("/vehicules")
    def save_vehicle(
        request: Request,
        plaque: Annotated[str, Form()] = "",
        nom: Annotated[str, Form()] = "",
        groupe: Annotated[str, Form()] = "",
    ):
        plate, name, group = clean(plaque), nom.strip()[:60], groupe.strip()[:40]
        if not MIN_LENGTH <= len(plate) <= 12 or "?" in plate or not name:
            error = "Indiquez une plaque complète et un nom."
            return vehicles_page(request, 400, error, plate=plaque, name=nom, group=groupe)
        repository.save_vehicle(Vehicle(plate, name, group))
        return RedirectResponse("/vehicules", 303)

    @app.post("/vehicules/retirer")
    def remove_vehicle(plaque: Annotated[str, Form()]):
        repository.remove_vehicle(clean(plaque))
        return RedirectResponse("/vehicules", 303)

    # --- zones

    @app.get("/cameras/{camera_id}")
    def zones(request: Request, camera_id: str):
        current = camera(camera_id)
        data = {"include": current.zones.include, "exclude": current.zones.exclude}
        return page(request, "camera.html", tab="live", camera_id=camera_id, zones=data)

    @app.put("/api/cameras/{camera_id}/zones", status_code=204)
    def save_zones(camera_id: str, zones: ZonesConfig):
        current = camera(camera_id)
        new = ZoneFilter(zones.include, zones.exclude)
        repository.save_zones(camera_id, new)
        current.zones = new  # appliqué dès l'image suivante

    return app

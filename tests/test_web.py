import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import FakeTransport, det
from test_controller import ListSource, ScriptedDetector

from yolo_personn.config import CameraConfig, WebConfig
from yolo_personn.controllers.camera_controller import CameraController
from yolo_personn.controllers.web_controller import create_app
from yolo_personn.models.domain import Category, PresenceEvent, Sighting
from yolo_personn.models.parking import SpotChange
from yolo_personn.models.plates import Passage, Vehicle
from yolo_personn.models.repository import Repository
from yolo_personn.services.photo_store import PhotoStore
from yolo_personn.services.video import Frame
from yolo_personn.views.mqtt_messages import MqttView

IMAGE = np.zeros((90, 160, 3), np.uint8)


@pytest.fixture
def site(tmp_path):
    repository, store = Repository(":memory:"), PhotoStore(tmp_path)
    passage = Passage("cam", 1000, "1ABC234", 0.9, 5)
    repository.add_passage(passage)
    sighting = Sighting("cam", Category.VEHICLE, "car", 0.9, 1000, 1002, passage_id=passage.id)
    sighting.photo = store.save(sighting, IMAGE)
    repository.add_sighting(sighting)
    repository.add_event(PresenceEvent("cam", Category.ANIMAL, "cat", 0.8, 1000, 1005, 1005))
    camera = CameraController(
        CameraConfig(id="cam", name="Entrée <b>", url="rtsp://u:secret@h/"),
        ListSource([]),
        ScriptedDetector([det()]),
        FakeTransport(),
        MqttView("b"),
        repository,
    )

    def client(**web):
        app = create_app(WebConfig(**web), {"cam": camera}, repository, store)
        return TestClient(app, base_url="http://127.0.0.1:8080")

    client.repository, client.camera, client.photo = repository, camera, sighting.id
    return client


def test_every_page_renders_escaped_and_without_secret(site):
    client = site()
    for path in ("/", "/passages", "/evenements", "/vehicules", "/cameras/cam", "/static/live.js"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert "<b>" not in response.text and "secret" not in response.text
        assert "default-src 'self'" in response.headers["content-security-policy"]
    assert "1ABC234" in client.get("/passages").text and "animal" in client.get("/evenements").text


def test_live_image_and_state(site):
    client = site()
    assert client.get("/cameras/cam/image.jpg").status_code == 404
    for i in range(4):
        site.camera._step(Frame(IMAGE, i))
    assert client.get("/cameras/cam/image.jpg").content[:2] == b"\xff\xd8"
    assert client.get("/api/live").json() == {
        "cam": {"online": True, "spots": [], "present": {"person": "personne"}}
    }
    assert client.get("/cameras/nope").status_code == 404


def test_search_photo_and_export(site):
    client = site()
    assert "Aucun passage" in client.get("/passages?plaque=ZZZ").text
    assert "Aucun passage" in client.get("/passages?du=2026-01-01").text
    assert client.get("/passages?du=demain").status_code == 400
    assert client.get("/passages?page=abc&au=").status_code == 200
    assert client.get(f"/photos/{site.photo}.jpg").content[:2] == b"\xff\xd8"
    assert client.get("/photos/..%2F..%2Fetc%2Fpasswd.jpg").status_code == 404
    site.repository.save_vehicle(Vehicle("1ABC234", "=1+1", "famille"))
    assert ";voiture;1ABC234;'=1+1;famille;" in client.get("/passages.csv").text
    assert "Aucun passage" in client.get("/passages?inconnus=1").text


def test_pagination(site):
    for i in range(60):
        site.repository.add_passage(Passage("cam", 2000 + i, "2XYZ567", 0.9, 5))
    first, second = site().get("/passages?plaque=xyz").text, site().get("/passages?plaque=xyz&page=2").text
    assert "Plus anciens" in first and "Plus récents" not in first and "plaque=xyz&amp;page=2" in first
    assert "Plus récents" in second and "Plus anciens" not in second


def test_vehicle_form(site):
    client = site()
    assert client.post("/vehicules", data={"plaque": "1-abc-234", "nom": "Maman"}).status_code == 200
    assert site.repository.vehicles() == [Vehicle("1ABC234", "Maman", "")]
    bad = client.post("/vehicules", data={"plaque": "1A?", "nom": "x"})
    assert bad.status_code == 400 and "plaque complète" in bad.text
    client.post("/vehicules/retirer", data={"plaque": "1ABC234"})
    assert site.repository.vehicles() == []


def test_zones_apply_immediately_and_survive_restart(site):
    top = {"include": [], "exclude": [[[0, 0], [1, 0], [1, 0.5]]]}
    assert site().put("/api/cameras/cam/zones", json=top).status_code == 204
    assert not site.camera.zones.accepts((0.9, 0.2))
    assert not site.repository.zones("cam").accepts((0.9, 0.2))
    for bad in ({"exclude": [[[0, 0], [1, 0]]]}, {"exclude": [[[0, 0], [2, 0], [1, 1]]]}):
        assert site().put("/api/cameras/cam/zones", json=bad).status_code == 422


def test_other_sites_cannot_read_or_write(site):
    client = site()
    data = {"plaque": "1ABC234", "nom": "x"}
    assert client.post("/vehicules", data=data, headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.post("/vehicules", data=data, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example:8080"}).status_code == 421
    assert site.repository.vehicles() == []


def test_password_protects_everything(site):
    client = site(host="0.0.0.0", password="pässword")
    for path in ("/", "/api/live", "/static/style.css", f"/photos/{site.photo}.jpg"):
        assert client.get(path).status_code == 401
    assert client.get("/", auth=("admin", "nope")).status_code == 401
    assert client.get("/", headers={"Authorization": "Basic %%%"}).status_code == 401
    assert client.get("/", auth=("admin", "pässword".encode())).status_code == 200


def test_outing_is_one_card_with_departure(site):
    client = site()
    for at in (5000, 5030, 5060):
        site.repository.add_sighting(
            Sighting("cam", Category.PERSON, "person", 0.9, at, at + 5, photo="x.jpg")
        )
    site.repository.add_spot_change(SpotChange("cam", "Place <1>", False, 5100))
    text = client.get("/passages").text
    assert text.count('class="outing"') == 1 and "3 photos" in text and "Départ Place &lt;1&gt;" in text
    assert 'class="outing"' not in client.get("/passages?detail=1").text
    assert "Départ" not in client.get("/passages?categorie=person").text

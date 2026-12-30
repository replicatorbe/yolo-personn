from pathlib import Path

import pytest

from yolo_personn.config import ConfigError, load_config
from yolo_personn.models.domain import Category

EXAMPLE = Path(__file__).parent.parent / "config" / "config.example.yaml"
SECRET = "p@ss:/w#rd"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # aucun .env réel n'est lu
    values = {
        "NVR_HOST": "nvr.example", "NVR_USER": "viewer", "NVR_PASSWORD": SECRET,
        "MQTT_HOST": "broker.example", "MQTT_PORT": "1883", "MQTT_USER": "", "MQTT_PASSWORD": "",
        "WEB_USER": "admin", "WEB_PASSWORD": "",
    }  # fmt: skip
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_example_is_valid_and_overrides_defaults():
    config = load_config(EXAMPLE)
    entree, portail, jardin, parking = config.cameras
    assert portail.plates and not entree.plates
    assert entree.confidence[Category.PERSON] == 0.45 and entree.fps == 4
    assert Category.VEHICLE not in jardin.confidence
    assert config.mqtt.username is None and config.mqtt.password is None
    assert parking.plate_area.rotate == 90


def test_password_is_quoted_in_url_and_hidden_in_repr():
    config = load_config(EXAMPLE)
    assert "viewer:p%40ss%3A%2Fw%23rd@nvr.example:554" in config.cameras[0].url
    assert "p%40ss" not in repr(config)


def test_errors_never_show_values(monkeypatch, tmp_path):
    monkeypatch.setenv("MQTT_PORT", SECRET)
    with pytest.raises(ConfigError) as error:
        load_config(EXAMPLE)
    assert "mqtt.port" in str(error.value) and SECRET not in str(error.value)


def test_missing_variable_is_named(monkeypatch):
    monkeypatch.delenv("NVR_PASSWORD")
    with pytest.raises(ConfigError, match="NVR_PASSWORD"):
        load_config(EXAMPLE)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "mqtt: {host: h}\ncameras: []",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u}, {id: a, name: B, url: u}]",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u, enabled: false}]",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u, typo: 1}]",
        "mqtt: {host: h}\ncameras: [{id: a/b, name: A, url: u}]",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u, plates: true, confidence: {person: 0.5}}]",
        "mqtt: {host: h}\nweb: {host: 0.0.0.0}\ncameras: [{id: a, name: A, url: u}]",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u, plate_area: {box: [0, 0, 1, 1]}}]",
        "mqtt: {host: h}\ncameras: [{id: a, name: A, url: u, plates: true, plate_area: {box: [1, 0, 0, 1]}}]",
        "mqtt: {host: h}\nalerts: [{id: n, name: N, from: '25:00'}]\ncameras: [{id: a, name: A, url: u}]",
        "mqtt: {host: h}\nalerts: [{id: n, name: N, cameras: [b]}]\ncameras: [{id: a, name: A, url: u}]",
        "mqtt: {host: h}\nalerts: [{id: n, name: N, confirm: [b]}]\ncameras: [{id: a, name: A, url: u}]",
        "mqtt: [",
    ],
)
def test_invalid_configurations(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path, text))


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="absent"):
        load_config(tmp_path / "nope.yaml")


def test_alert_hours_work_with_and_without_quotes(tmp_path):
    text = "mqtt: {host: h}\nalerts: [{id: n, name: N, from: 23:00, to: '06:30'}]\n"
    text += "cameras: [{id: a, name: A, url: u}]"
    path = tmp_path / "c.yaml"
    path.write_text(text)
    rule = load_config(path).alerts[0].rule()
    assert (rule.start, rule.end) == (23 * 60, 6 * 60 + 30)

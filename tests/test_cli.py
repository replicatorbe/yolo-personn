import csv
from datetime import datetime

import pytest

from yolo_personn.__main__ import main
from yolo_personn.models.plates import Passage
from yolo_personn.models.repository import PlateRepository


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "c.yaml"
    config.write_text(
        "mqtt: {host: h}\nplates: {database: p.db}\ncameras: [{id: a, name: A, url: u}]", encoding="utf-8"
    )
    repository = PlateRepository(tmp_path / "p.db")
    for day, hour, plate in ((1, 10, "1ABC234"), (2, 23, "2XYZ567"), (3, 1, "2XYZ567")):
        repository.add_passage(Passage("a", datetime(2026, 1, day, hour).timestamp(), plate, 0.95, 5))
    repository.close()

    def run(*args):
        code = main(["-c", str(config), *args])
        return code, capsys.readouterr().out

    return run


def test_vehicle_added_later_names_past_passages(cli):
    assert "Maman" in cli("vehicles", "add", "1-abc-234", "Maman", "--group", "famille")[1]
    assert "1ABC234    Maman (famille)" in cli("passages", "--plate", "abc")[1]
    assert "2 passage(s)" in cli("passages", "--unknown")[1]
    assert cli("vehicles", "remove", "1ABC234") == (0, "")
    assert cli("vehicles", "remove", "1ABC234")[0] == 1


def test_period_includes_the_whole_last_day(cli):
    assert "1 passage(s)" in cli("passages", "--from", "2026-01-02", "--to", "2026-01-02")[1]
    assert "0 passage(s)" in cli("passages", "--from", "2026-01-02", "--to", "2026-01-02T22:00")[1]


def test_csv_export(cli, tmp_path):
    cli("passages", "--csv", "out.csv")
    with open(tmp_path / "out.csv", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file, delimiter=";"))
    assert rows[0][2] == "plaque" and len(rows) == 4
    assert (tmp_path / "out.csv").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("args", [("passages", "--to", "hier"), ("vehicles", "add", "A?", "x")])
def test_bad_arguments(cli, args):
    with pytest.raises(SystemExit):
        cli(*args)

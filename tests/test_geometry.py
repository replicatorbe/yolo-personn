from yolo_personn.models.geometry import ZoneFilter

LEFT = [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]
TOP = [(0, 0), (1, 0), (1, 0.3), (0, 0.3)]


def test_no_zone_accepts_everything():
    assert ZoneFilter([], []).accepts((0.9, 0.9))


def test_include_and_exclude():
    zones = ZoneFilter([LEFT], [TOP])
    assert zones.accepts((0.2, 0.6))
    assert not zones.accepts((0.8, 0.6))
    assert not zones.accepts((0.2, 0.1))


def test_object_cut_by_image_bottom_is_inside():
    assert ZoneFilter([LEFT], []).accepts((0.2, 1.0))

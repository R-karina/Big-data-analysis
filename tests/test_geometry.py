
from types import SimpleNamespace

from src.zones.geometry import bottom_center, point_in_polygon


def test_bottom_center():
    detection = SimpleNamespace(
        x1=100,
        y1=50,
        x2=180,
        y2=250
    )

    assert bottom_center(detection) == (140, 250)


def test_point_inside_polygon():
    polygon = [
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100)
    ]

    assert point_in_polygon((50, 50), polygon) is True


def test_point_outside_polygon():
    polygon = [
        (0, 0),
        (100, 0),
        (100, 100),
        (0, 100)
    ]

    assert point_in_polygon((150, 50), polygon) is False

def test_bottom_center_with_dict():
    track = {
        "x1": 100,
        "y1": 50,
        "x2": 180,
        "y2": 250
    }

    assert bottom_center(track) == (140, 250)
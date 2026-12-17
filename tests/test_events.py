
from src.events.event_engine import EventEngine


# Создаём прямоугольную контролируемую зону
POLYGON = [
    (100, 100),
    (300, 100),
    (300, 300),
    (100, 300)
]


def create_track(
    track_id=1,
    class_name="person",
    confidence=0.9,
    x1=150,
    y1=120,
    x2=200,
    y2=250
):
    """Создаёт тестовый объект для проверки EventEngine."""
    return {
        "track_id": track_id,
        "class_name": class_name,
        "confidence": confidence,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2
    }


def test_event_after_five_frames():
    engine = EventEngine(POLYGON, min_frames=5)

    track = create_track()

    # На первых четырёх кадрах события ещё нет
    for _ in range(4):
        assert engine.update([track]) == []

    # На пятом кадре событие должно появиться
    events = engine.update([track])

    assert len(events) == 1
    assert events[0]["event_type"] == "person_in_restricted_zone"
    assert events[0]["track_id"] == 1


def test_no_event_for_low_confidence():
    engine = EventEngine(POLYGON, min_frames=5)

    track = create_track(confidence=0.3)

    for _ in range(6):
        assert engine.update([track]) == []


def test_no_event_for_object_outside_roi():
    engine = EventEngine(POLYGON, min_frames=5)

    track = create_track(
        x1=400,
        y1=120,
        x2=450,
        y2=250
    )

    for _ in range(6):
        assert engine.update([track]) == []


def test_no_event_for_vehicle():
    engine = EventEngine(POLYGON, min_frames=5)

    track = create_track(class_name="car")

    for _ in range(6):
        assert engine.update([track]) == []

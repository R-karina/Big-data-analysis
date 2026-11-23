
from src.events.ppe import ppe_violation, PPEEventEngine


def create_person(
    track_id=1,
    y1=100,
    y2=300
):
    """Создаёт тестового человека."""

    return {
        "track_id": track_id,
        "class_name": "person",
        "confidence": 0.9,
        "x1": 100,
        "y1": y1,
        "x2": 200,
        "y2": y2
    }


def create_helmet():
    """Создаёт тестовую обнаруженную каску."""

    return {
        "track_id": 10,
        "class_name": "Hardhat",
        "confidence": 0.9,
        "x1": 130,
        "y1": 110,
        "x2": 160,
        "y2": 140
    }


def create_vest():
    """Создаёт тестовый обнаруженный жилет."""

    return {
        "track_id": 11,
        "class_name": "Safety vest",
        "confidence": 0.9,
        "x1": 120,
        "y1": 160,
        "x2": 180,
        "y2": 240
    }


def test_person_has_all_ppe():
    person = create_person()

    violations = ppe_violation(
        person,
        [create_helmet()],
        [create_vest()]
    )

    assert violations == []


def test_person_without_helmet():
    person = create_person()

    violations = ppe_violation(
        person,
        [],
        [create_vest()]
    )

    assert violations == ["ppe_helmet_missing"]


def test_person_without_vest():
    person = create_person()

    violations = ppe_violation(
        person,
        [create_helmet()],
        []
    )

    assert violations == ["ppe_vest_missing"]


def test_person_without_all_ppe():
    person = create_person()

    violations = ppe_violation(
        person,
        [],
        []
    )

    assert "ppe_helmet_missing" in violations
    assert "ppe_vest_missing" in violations


def test_person_too_small():
    person = create_person(y1=100, y2=180)

    violations = ppe_violation(
        person,
        [],
        []
    )

    assert violations == []


def test_ppe_event_after_five_frames():
    engine = PPEEventEngine(min_frames=5)

    # У человека есть жилет, но нет каски
    tracks = [
        create_person(),
        create_vest()
    ]

    # Первые четыре кадра не должны формировать событие
    for _ in range(4):
        assert engine.update(tracks) == []

    # На пятом кадре событие должно появиться
    events = engine.update(tracks)

    assert len(events) == 1
    assert events[0]["event_type"] == "ppe_helmet_missing"
    assert events[0]["track_id"] == 1


def test_ppe_event_is_not_repeated():
    engine = PPEEventEngine(min_frames=5)

    tracks = [
        create_person(),
        create_vest()
    ]

    # Подтверждаем нарушение
    for _ in range(5):
        engine.update(tracks)

    # Повторное событие для того же непрерывного нарушения
    # не должно формироваться на каждом кадре
    assert engine.update(tracks) == []

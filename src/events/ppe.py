
from src.events.temporal import TemporalConfirmer


def is_inside(point: tuple[int, int], bbox: tuple[int, int, int, int]) -> bool:
    """
    Проверяет, находится ли точка внутри рамки человека.
    """

    x, y = point
    x1, y1, x2, y2 = bbox

    return x1 <= x <= x2 and y1 <= y <= y2


def get_center(track: dict) -> tuple[int, int]:
    """
    Вычисляет центральную точку рамки обнаруженного объекта.
    """

    x = (track["x1"] + track["x2"]) // 2
    y = (track["y1"] + track["y2"]) // 2

    return x, y


def ppe_violation(
    person: dict,
    helmets: list[dict],
    vests: list[dict],
    min_person_height: int = 120
) -> list[str]:
    """
    Проверяет наличие каски и жилета у человека.

    Если элемент СИЗ отсутствует, возвращает тип нарушения.
    """

    # Определяем высоту рамки человека
    person_height = person["y2"] - person["y1"]

    # Если человек слишком маленький, проверку не выполняем
    if person_height < min_person_height:
        return []

    # Получаем координаты рамки человека
    person_bbox = (
        person["x1"],
        person["y1"],
        person["x2"],
        person["y2"]
    )

    # Проверяем наличие каски внутри рамки человека
    has_helmet = any(
        is_inside(get_center(helmet), person_bbox)
        for helmet in helmets
    )

    # Проверяем наличие жилета внутри рамки человека
    has_vest = any(
        is_inside(get_center(vest), person_bbox)
        for vest in vests
    )

    violations = []

    # Если каска не обнаружена, добавляем нарушение
    if not has_helmet:
        violations.append("ppe_helmet_missing")

    # Если жилет не обнаружен, добавляем нарушение
    if not has_vest:
        violations.append("ppe_vest_missing")

    return violations


class PPEEventEngine:
    """
    Проверяет наличие СИЗ и формирует события нарушений.
    """

    def __init__(
        self,
        min_person_height: int = 120,
        min_frames: int = 5,
        helmet_confidence_threshold: float = 0.50,
        vest_confidence_threshold: float = 0.70
    ):
        self.min_person_height = min_person_height

        # Минимальная уверенность обнаружения каски
        self.helmet_confidence_threshold = helmet_confidence_threshold

        # Более строгий порог для обнаружения жилета
        self.vest_confidence_threshold = vest_confidence_threshold

        # Временное подтверждение нарушений
        self.helmet_temporal = TemporalConfirmer(min_frames)
        self.vest_temporal = TemporalConfirmer(min_frames)

        # Запоминаем уже сформированные события
        self.reported_helmet = set()
        self.reported_vest = set()
        
    def update(self, tracks: list[dict]) -> list[dict]:
        """
        Анализирует объекты текущего кадра.
        Возвращает подтверждённые нарушения СИЗ.
        """

        # Разделяем обнаруженные объекты по классам
        persons = []
        helmets = []
        vests = []

        for track in tracks:
            class_name = track["class_name"].strip().lower()

            confidence = track["confidence"]

            # Добавляем человека
            if class_name == "person":
                persons.append(track)

            # Добавляем каску, если уверенность достаточная
            elif class_name in ("hardhat", "helmet"):
                if confidence >= self.helmet_confidence_threshold:
                    helmets.append(track)

            # Добавляем жилет только при высокой уверенности
            elif class_name in ("safety vest", "vest"):
                if confidence >= self.vest_confidence_threshold:
                    vests.append(track)



        missing_helmet_ids = []
        missing_vest_ids = []

        # Проверяем СИЗ у каждого человека
        for person in persons:
            violations = ppe_violation(
                person,
                helmets,
                vests,
                self.min_person_height
            )

            if "ppe_helmet_missing" in violations:
                missing_helmet_ids.append(person["track_id"])

            if "ppe_vest_missing" in violations:
                missing_vest_ids.append(person["track_id"])

        # Подтверждаем нарушения на нескольких кадрах
        confirmed_helmet = self.helmet_temporal.update(
            missing_helmet_ids
        )

        confirmed_vest = self.vest_temporal.update(
            missing_vest_ids
        )

        events = []

        # Формируем событие об отсутствии каски
        for track_id in confirmed_helmet - self.reported_helmet:
            events.append({
                "event_type": "ppe_helmet_missing",
                "track_id": track_id,
                "message": "У человека отсутствует защитная каска"
            })

        # Формируем событие об отсутствии жилета
        for track_id in confirmed_vest - self.reported_vest:
            events.append({
                "event_type": "ppe_vest_missing",
                "track_id": track_id,
                "message": "У человека отсутствует защитный жилет"
            })

        # Запоминаем уже сформированные события,
        # чтобы не создавать их повторно на каждом кадре
        self.reported_helmet = confirmed_helmet
        self.reported_vest = confirmed_vest

        return events

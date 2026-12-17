
import time

from src.zones.geometry import bottom_center, point_in_polygon
from src.events.temporal import TemporalConfirmer, TemporalConfirm


class EventEngine:
    """
    Проверяет условия возникновения событий:
    нахождение человека в контролируемой зоне
    и обнаружение разлива нефти.
    """

    def __init__(
        self,
        polygon_px: list[tuple[int, int]],
        confidence_threshold: float = 0.5,
        min_frames: int = 5,
        cooldown_sec: float = 10,
        confirmation_n: int = 3,
        confirmation_m: int = 5,
        spill_confidence_threshold: float = 0.25
    ):
        self.polygon_px = polygon_px
        self.confidence_threshold = confidence_threshold
        self.cooldown_sec = cooldown_sec

        # Подтверждение нахождения человека в зоне
        self.temporal = TemporalConfirmer(
            min_frames=min_frames
        )

        self.last_event_times = {}

        # Подтверждение обнаружения разлива нефти
        self.spill_temporal = TemporalConfirm(
            n=confirmation_n,
            m=confirmation_m
        )

        self.spill_confidence_threshold = spill_confidence_threshold
        self.last_spill_event_time = None

    def update(self, tracks: list[dict]) -> list[dict]:
        """Анализирует объекты текущего кадра."""

        qualified_tracks = []

        for track in tracks:

            if track["class_name"].lower() != "person":
                continue

            if track["confidence"] < self.confidence_threshold:
                continue

            point = bottom_center(track)

            if not point_in_polygon(point, self.polygon_px):
                continue

            qualified_tracks.append(track["track_id"])

        confirmed_ids = self.temporal.update(
            qualified_tracks
        )

        events = []
        current_time = time.monotonic()

        for track_id in confirmed_ids:

            last_time = self.last_event_times.get(track_id)

            if last_time is not None:
                elapsed = current_time - last_time

                if elapsed < self.cooldown_sec:
                    continue

            events.append({
                "event_type": "person_in_restricted_zone",
                "track_id": track_id,
                "message": "Человек находится в контролируемой зоне"
            })

            print(
                f"Cooldown запущен для ID {track_id}: "
                f"{self.cooldown_sec} секунд"
            )

            self.last_event_times[track_id] = current_time

        return events

    def update_spill(self, result, class_names) -> list[dict]:
        """
        Проверяет результаты сегментации разливов нефти.
        Подтверждает обнаружение по схеме N из M кадров.
        """

        spill_classes = {
            "oil",
            "emulsion",
            "sheen"
        }

        best_detection = None

        if result.boxes is not None:

            for cls, conf, box in zip(
                result.boxes.cls,
                result.boxes.conf,
                result.boxes.xyxy
            ):
                class_id = int(cls)
                confidence = float(conf)

                if isinstance(class_names, dict):
                    class_name = class_names.get(class_id, "")
                else:
                    class_name = class_names[class_id]

                if class_name not in spill_classes:
                    continue

                if confidence < self.spill_confidence_threshold:
                    continue

                if (
                    best_detection is None
                    or confidence > best_detection["confidence"]
                ):
                    coordinates = box.tolist()

                    best_detection = {
                        "class_name": class_name,
                        "confidence": confidence,
                        "coordinates": {
                            "x1": round(coordinates[0], 2),
                            "y1": round(coordinates[1], 2),
                            "x2": round(coordinates[2], 2),
                            "y2": round(coordinates[3], 2)
                        }
                    }

        detected = best_detection is not None

        confirmed = self.spill_temporal.update(detected)

        if not confirmed:
            return []

        current_time = time.monotonic()

        if self.last_spill_event_time is not None:
            elapsed = current_time - self.last_spill_event_time

            if elapsed < self.cooldown_sec:
                return []

        self.last_spill_event_time = current_time

        return [{
            "event_type": "spill_detected",
            "confidence": best_detection["confidence"],
            "coordinates": {
                **best_detection["coordinates"],
                "class_name": best_detection["class_name"]
            },
            "message": (
                f"Обнаружен разлив нефти: "
                f"{best_detection['class_name']}"
            )
        }]

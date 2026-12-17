
import json
import cv2

from pathlib import Path
from src.events.models import Event


class EventStorage:
    """
    Сохраняет события системы в формате JSON
    и изображения, связанные с событиями.
    """

    def __init__(self, base_dir="events"):
        self.base_dir = Path(base_dir)

    def get_event_dir(self, event: Event) -> Path:
        """Возвращает папку конкретного события."""

        event_date = event.timestamp[:10]

        event_dir = (
            self.base_dir
            / event_date[:4]
            / event_date[5:7]
            / event_date[8:10]
            / event.event_id
        )

        event_dir.mkdir(parents=True, exist_ok=True)

        return event_dir

    def save_event(self, event: Event) -> Path:
        """Сохраняет событие в JSON."""

        event_dir = self.get_event_dir(event)
        file_path = event_dir / "event.json"

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                event.to_dict(),
                file,
                ensure_ascii=False,
                indent=4
            )

        return file_path

    def save_snapshot(self, event: Event, frame) -> Path:
        """Сохраняет изображение события."""

        event_dir = self.get_event_dir(event)
        snapshot_path = event_dir / "snapshot.jpg"

        success = cv2.imwrite(str(snapshot_path), frame)

        if not success:
            raise IOError("Не удалось сохранить снимок события")

        event.snapshot = str(snapshot_path)

        return snapshot_path

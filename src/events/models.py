
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass
class Event:
    """
    Общая структура события системы видеонаблюдения.
    """

    event_type: str
    track_id: int | None = None
    camera_id: str = "camera_1"
    confidence: float | None = None
    coordinates: dict | None = None
    snapshot: str | None = None
    status: str = "new"

    event_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    timestamp: str = field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    message: str | None = None

    def to_dict(self) -> dict:
        """Преобразует событие в словарь."""

        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "confidence": self.confidence,
            "track_id": self.track_id,
            "coordinates": self.coordinates,
            "snapshot": self.snapshot,
            "status": self.status,
            "message": self.message
        }

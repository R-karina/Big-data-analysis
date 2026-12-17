
from src.events.models import Event
from src.events.storage import EventStorage

import numpy as np


event = Event(
    event_type="ppe_helmet_missing",
    track_id=12,
    camera_id="camera_1",
    confidence=0.92,
    coordinates={
        "x1": 100,
        "y1": 50,
        "x2": 250,
        "y2": 400
    },
    message="У человека отсутствует защитная каска"
)

print("Тип события:", event.event_type)
print("ID события:", event.event_id)
print("Время:", event.timestamp)
print("Камера:", event.camera_id)
print("Описание:", event.message)

print("\nДанные события:")
print(event.to_dict())

# Проверяем сохранение события
# Создаём хранилище
storage = EventStorage()

# Создаём тестовый кадр
frame = np.zeros((480, 640, 3), dtype=np.uint8)

# Сначала сохраняем снимок
snapshot_path = storage.save_snapshot(event, frame)

# Затем сохраняем событие с путём к снимку
file_path = storage.save_event(event)

print("\nСнимок сохранён:")
print(snapshot_path)

print("\nСобытие сохранено:")
print(file_path)

print("Путь в событии:", event.snapshot)
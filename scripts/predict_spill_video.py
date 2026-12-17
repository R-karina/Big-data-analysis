
import cv2
from ultralytics import YOLO

from src.events.event_engine import EventEngine
from src.events.models import Event
from src.events.storage import EventStorage


# Загружаем обученную модель
model = YOLO(
    "runs/spill2/yolo11n_seg/weights/best.pt"
)

# Открываем исходное видео
video = cv2.VideoCapture("data/spill_v.mp4")

if not video.isOpened():
    raise RuntimeError("Не удалось открыть видео")

# Начинаем обработку с 30-й секунды
start_time = 30
video.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

# Получаем параметры видео
fps = video.get(cv2.CAP_PROP_FPS)

# Создаём компоненты системы событий
event_engine = EventEngine(
    polygon_px=[],
    confidence_threshold=0.5,
    min_frames=5,
    cooldown_sec=10,
    confirmation_n=3,
    confirmation_m=5,
    spill_confidence_threshold=0.25
)

event_storage = EventStorage(
    base_dir="events"
)

try:
    while True:
        ret, frame = video.read()

        if not ret:
            break

        # Обнаруживаем разливы нефти
        results = model.predict(
            frame,
            imgsz=640,
            conf=0.25,
            device="mps",
            verbose=False
        )

        result = results[0]

        # Передаём результаты сегментации в Event Engine
        detected_events = event_engine.update_spill(
            result,
            model.names
        )

        # Сохраняем подтверждённые события
        for event_data in detected_events:

            event = Event(
                event_type=event_data["event_type"],
                confidence=event_data["confidence"],
                coordinates=event_data["coordinates"],
                message=event_data["message"],
                camera_id="camera_1"
            )

            # Сохраняем снимок
            event_storage.save_snapshot(event, frame)

            # Сохраняем JSON
            event_file = event_storage.save_event(event)

            print("\nСОБЫТИЕ ОБНАРУЖЕНО!")
            print("Тип:", event.event_type)
            print("Уверенность:", event.confidence)
            print("Координаты:", event.coordinates)
            print("Файл:", event_file)

        # Отображаем кадр с маской
        annotated_frame = result.plot()

        cv2.imshow(
            "Spill Detection",
            annotated_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:
    video.release()
    cv2.destroyAllWindows()

print("Обработка видео завершена!")

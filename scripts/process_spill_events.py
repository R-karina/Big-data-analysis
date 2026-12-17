
import cv2
import time
import sys
from pathlib import Path

# Добавляем корневую папку проекта в пути поиска Python
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


from pathlib import Path
from time import perf_counter
from ultralytics import YOLO

from src.events.temporal import TemporalConfirm
from src.events.models import Event
from src.events.storage import EventStorage

from src.monitoring.latency_monitor import LatencyMonitor
from src.monitoring.system_monitor import SystemMonitor


# ============================================================
#                         НАСТРОЙКИ
# ============================================================

MODEL_PATH = "runs/spill2/yolo11n_seg/weights/best.pt"
VIDEO_PATH = "data/spill_v.mp4"

START_TIME = 30

CONFIDENCE_THRESHOLD = 0.25

# Временное подтверждение: 3 обнаружения из 5 кадров
temporal = TemporalConfirm(n=3, m=5)


# ============================================================
#                         ИНИЦИАЛИЗАЦИЯ
# ============================================================

model = YOLO(MODEL_PATH)

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise RuntimeError("Не удалось открыть видео")

video.set(
    cv2.CAP_PROP_POS_MSEC,
    START_TIME * 1000
)

storage = EventStorage(base_dir="events")

latency = LatencyMonitor()
system_monitor = SystemMonitor(log_interval=5)

benchmark_dir = Path("runs/spill2/benchmark")
benchmark_dir.mkdir(parents=True, exist_ok=True)

# Состояние обнаружения разлива
spill_active = False

# Счётчики
processed_frames = 0
saved_events = 0

start_time = perf_counter()


# ============================================================
#                      ОБРАБОТКА ВИДЕО
# ============================================================

while True:

    frame_start = latency.start()

    # --------------------------------------------------------
    # Чтение кадра
    # --------------------------------------------------------

    capture_start = latency.start()

    ret, frame = video.read()

    latency.stop("capture", capture_start)

    if not ret:
        break

    processed_frames += 1

    # --------------------------------------------------------
    # Обнаружение объектов
    # --------------------------------------------------------

    inference_start = latency.start()

    results = model.predict(
        frame,
        imgsz=640,
        conf=CONFIDENCE_THRESHOLD,
        device="mps",
        verbose=False
    )

    latency.stop("inference", inference_start)

    result = results[0]

    # --------------------------------------------------------
    # Поиск класса Oil
    # --------------------------------------------------------

    event_detected = False
    best_confidence = 0.0
    best_coordinates = None

    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        confidence = float(box.conf[0])

        if class_name.lower() != "oil":
            continue

        event_detected = True

        if confidence > best_confidence:

            best_confidence = confidence

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            best_coordinates = {
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2)
            }

    # --------------------------------------------------------
    # Временное подтверждение
    # --------------------------------------------------------

    event_start = latency.start()

    confirmed = temporal.update(event_detected)

    # Создаём событие только один раз
    # до полного исчезновения обнаружения из окна

    if confirmed and not spill_active:

        annotated_frame = result.plot()

        event = Event(
            event_type="spill_detected",
            camera_id="spill_video",
            confidence=best_confidence,
            coordinates=best_coordinates,
            message="Обнаружен нефтяной разлив"
        )

        # Сначала сохраняем снимок
        storage.save_snapshot(
            event,
            annotated_frame
        )

        # Затем сохраняем JSON
        event_path = storage.save_event(event)

        saved_events += 1
        spill_active = True

        print("\nОбнаружен нефтяной разлив!")
        print(f"Event ID: {event.event_id}")
        print(f"Confidence: {best_confidence:.3f}")
        print(f"JSON: {event_path}")
        print(f"Snapshot: {event.snapshot}")

    # Сбрасываем состояние, когда пять последних кадров
    # не содержат обнаружения Oil

    if sum(temporal.window) == 0:
        spill_active = False

    latency.stop("event_processing", event_start)

    # --------------------------------------------------------
    # Мониторинг ресурсов
    # --------------------------------------------------------

    system_monitor.update()

    # --------------------------------------------------------
    # Отображение видео
    # --------------------------------------------------------

    annotated_frame = result.plot()

    cv2.imshow(
        "Spill Detection",
        annotated_frame
    )

    latency.stop("total_pipeline", frame_start)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break


# ============================================================
#                    ЗАВЕРШЕНИЕ РАБОТЫ
# ============================================================

video.release()
cv2.destroyAllWindows()

total_time = perf_counter() - start_time

print("\n========== РЕЗУЛЬТАТЫ РАБОТЫ ==========")

print(f"Обработано кадров: {processed_frames}")
print(f"Сохранено событий: {saved_events}")
print(f"Время обработки: {total_time:.2f} сек")

if total_time > 0:
    print(
        f"Средний FPS: "
        f"{processed_frames / total_time:.2f}"
    )

# Выводим статистику задержек
latency.print_statistics()

# Сохраняем benchmark
latency.save(
    benchmark_dir / "latency.json"
)

print(
    f"\nBenchmark сохранён: "
    f"{benchmark_dir / 'latency.json'}"
)

print("\nОбработка завершена!")

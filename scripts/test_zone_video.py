
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.tracking.tracker import Tracker
from src.events.event_engine import EventEngine
from src.events.models import Event
from src.events.storage import EventStorage
from src.monitoring.status_storage import StatusStorage

from src.logging.logger import (
    app_logger,
    event_logger,
    camera_logger
)

from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.latency_monitor import LatencyMonitor


# Корневая папка проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Видеозапись
VIDEO_PATH = ROOT_DIR / "data" / "test_ppe2.mp4"

# Обученная модель
MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "ppe_experiment_v2-2"
    / "weights"
    / "best.pt"
)

# Конфигурация трекера
TRACKER_CONFIG = ROOT_DIR / "configs" / "botsort_reid.yaml"

CONFIG_PATH = ROOT_DIR / "configs" / "configuration.yaml"

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


config = load_config()

events_config = config["events"]
thresholds_config = config["thresholds"]

CONFIDENCE_THRESHOLD = thresholds_config["confidence"]
MIN_FRAMES = events_config["confirmation_m"]
COOLDOWN_SEC = events_config["cooldown_sec"]

FRAME_SKIP = 5

def main():

    # Проверяем наличие файлов
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Видео не найдено: {VIDEO_PATH}")

    if not TRACKER_CONFIG.exists():
        raise FileNotFoundError(
            f"Конфигурация трекера не найдена: {TRACKER_CONFIG}"
        )

    app_logger.info("Запуск обнаружения людей в контролируемой зоне")
    app_logger.info(f"Используется видео: {VIDEO_PATH}")
    app_logger.info(f"Используется модель: {MODEL_PATH}")

    # Создаём трекер
    tracker = Tracker(
        model_path=str(MODEL_PATH),
        confidence=CONFIDENCE_THRESHOLD,
        tracker_config=str(TRACKER_CONFIG)
    )

    # Создаём мониторинг
    system_monitor = SystemMonitor(log_interval=5)
    latency_monitor = LatencyMonitor()

    status_storage = StatusStorage(
    ROOT_DIR / "logs" / "system_status.json"
    )

    fps_start = perf_counter()
    fps_frames = 0

    status_storage.save({
        "camera": "running",
        "fps": 0.0,
        "model": str(MODEL_PATH),
        "monitoring": "connected"
    })

    # Открываем видео
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        camera_logger.error(
            f"Не удалось открыть видео: {VIDEO_PATH}"
        )
        raise RuntimeError("Не удалось открыть видео")

    try:

        # Читаем первый кадр и измеряем время чтения
        start = perf_counter()
        ret, frame = cap.read()
        latency_monitor.add(
            "capture_ms",
            (perf_counter() - start) * 1000
        )

        if not ret:
            camera_logger.error("Не удалось прочитать первый кадр")
            raise RuntimeError("Не удалось прочитать первый кадр")

        # Получаем размеры кадра
        height, width = frame.shape[:2]

        # Тестовая контролируемая зона
        # Получаем координаты зоны из конфигурации
        zones_config = config["zones"]
        zone_config = zones_config["camera_1"]

        # Переводим относительные координаты в пиксели
        polygon = [
            (int(x * width), int(y * height))
            for x, y in zone_config["polygon"]
        ]

        # Создаём модуль проверки зоны
        event_engine = EventEngine(
            polygon_px=polygon,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            min_frames=MIN_FRAMES,
            cooldown_sec=COOLDOWN_SEC
        )

        # Создаём хранилище
        storage = EventStorage(
            base_dir=ROOT_DIR / "events"
        )

        frame_count = 0

        while True:

            # Читаем следующий кадр
            start = perf_counter()
            ret, frame = cap.read()
            capture_ms = (perf_counter() - start) * 1000

            if not ret:
                break

            latency_monitor.add("capture_ms", capture_ms)

            frame_count += 1

            # Пропускаем кадры, которые не нужно обрабатывать
            if frame_count % FRAME_SKIP != 0:
                continue

            # Начало измерения всего конвейера
            pipeline_start = perf_counter()

            # Обнаруживаем и отслеживаем объекты
            tracks, timings = tracker.update_with_timings(frame)

            # Время работы YOLO и трекера
            latency_monitor.add("model_track_ms", timings["model_track_ms"])

            # Время преобразования результатов трекинга
            latency_monitor.add("track_conversion_ms", timings["track_conversion_ms"])

            # Время отдельных этапов обработки YOLO
            latency_monitor.add("preprocessing_ms", timings["preprocess_ms"])
            latency_monitor.add("inference_ms", timings["inference_ms"])
            latency_monitor.add("postprocessing_ms", timings["postprocess_ms"])

            system_monitor.update()

            # Обновляем информацию для API
            fps_frames += 1
            current_time = perf_counter()
            elapsed = current_time - fps_start

            if elapsed >= 1:
                current_fps = fps_frames / elapsed

                status_storage.save({
                    "camera": "running",
                    "fps": round(current_fps, 2),
                    "model": str(MODEL_PATH),
                    "monitoring": "connected"
                })

                fps_frames = 0
                fps_start = current_time

            # Проверяем нахождение людей в зоне
            event_start = perf_counter()
            events = event_engine.update(tracks)
            latency_monitor.add(
                "event_processing_ms",
                (perf_counter() - event_start) * 1000
            )

            # Рисуем контролируемую зону
            polygon_array = np.array(
                polygon,
                dtype=np.int32
            )

            cv2.polylines(
                frame,
                [polygon_array],
                True,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                "CONTROLLED ZONE",
                polygon[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            # Рисуем обнаруженные объекты
            for track in tracks:

                if track["class_name"].lower() != "person":
                    continue

                x1 = track["x1"]
                y1 = track["y1"]
                x2 = track["x2"]
                y2 = track["y2"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f'Person ID:{track["track_id"]}'

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Обрабатываем сформированные события
            for event_data in events:

                track_id = event_data["track_id"]

                event_logger.warning(
                    f'Обнаружено событие: {event_data["event_type"]}, '
                    f'ID человека: {track_id}'
                )

                # Находим человека, для которого сформировано событие
                person = next(
                    (
                        track for track in tracks
                        if track["track_id"] == track_id
                        and track["class_name"].lower() == "person"
                    ),
                    None
                )

                if person is None:
                    continue

                # Создаём объект события
                event = Event(
                    event_type=event_data["event_type"],
                    track_id=track_id,
                    camera_id="camera_1",
                    confidence=person["confidence"],
                    coordinates={
                        "x1": person["x1"],
                        "y1": person["y1"],
                        "x2": person["x2"],
                        "y2": person["y2"]
                    },
                    message=event_data["message"]
                )

                # Сохраняем снимок
                snapshot_path = storage.save_snapshot(
                    event,
                    frame
                )

                # Сохраняем JSON
                json_path = storage.save_event(event)

                event_logger.info(
                    f"Событие сохранено: {event.event_id}, "
                    f"JSON: {json_path}, "
                    f"Snapshot: {snapshot_path}"
                )

                print("\nСформировано событие:")
                print(f"Тип: {event.event_type}")
                print(f"ID человека: {track_id}")
                print(f"Снимок: {snapshot_path}")
                print(f"JSON: {json_path}")

                cv2.putText(
                    frame,
                    "PERSON IN RESTRICTED ZONE!",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Показываем видео
            cv2.imshow("Zone Detection", frame)

            # Завершаем измерение конвейера
            latency_monitor.add(
                "total_pipeline_ms",
                (perf_counter() - pipeline_start) * 1000
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break


    finally:

        # Выводим результаты benchmark
        latency_monitor.print_statistics()

        # Сохраняем результаты
        latency_path = ROOT_DIR / "logs" / "zone_latency.json"
        latency_monitor.save(latency_path)

        print(f"\nРезультаты benchmark сохранены: {latency_path}")

        app_logger.info("Обработка видео контролируемой зоны завершена")

        status_storage.save({
            "camera": "stopped",
            "fps": 0.0,
            "model": str(MODEL_PATH),
            "monitoring": "connected"
        })

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

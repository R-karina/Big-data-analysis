import cv2
import threading
import time

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.tracking.tracker import Tracker
from src.events.ppe import PPEEventEngine
from src.events.models import Event
from src.events.storage import EventStorage
from src.logging.logger import app_logger, event_logger, camera_logger
from src.monitoring.system_monitor import SystemMonitor

from src.monitoring.latency_monitor import LatencyMonitor


# Источник видео:
# "video"  — обработка видеофайла
# "camera" — веб-камера
ALERT_DURATION = 3.0  # время показа сообщения в секундах

VIDEO_SOURCE = "camera"

VIDEO_PATH = ROOT_DIR / "data" / "ppe2.mp4"

CAMERA_ID = 0

MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "ppe_experiment_v2-2"
    / "weights"
    / "best.pt"
)

TRACKER_CONFIG = ROOT_DIR / "configs" / "botsort_reid.yaml"

CONFIDENCE_THRESHOLD = 0.50
MIN_PERSON_HEIGHT = 120
MIN_FRAMES = 5
START_SECONDS = 0


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найдена модель: {MODEL_PATH}")

    if VIDEO_SOURCE == "video" and not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Не найдено видео: {VIDEO_PATH}")
    
    if not TRACKER_CONFIG.exists():
        raise FileNotFoundError(
            f"Не найдена конфигурация трекера: {TRACKER_CONFIG}"
        )

    app_logger.info("Запуск PPE Detection")
    app_logger.info(f"Используется видео: {VIDEO_PATH}")
    app_logger.info(f"Используется модель: {MODEL_PATH}")

    tracker = Tracker(
        model_path=str(MODEL_PATH),
        confidence=CONFIDENCE_THRESHOLD,
        tracker_config=str(TRACKER_CONFIG)
    )

    ppe_engine = PPEEventEngine(
        min_person_height=MIN_PERSON_HEIGHT,
        min_frames=MIN_FRAMES
    )

    storage = EventStorage(base_dir=ROOT_DIR / "events")

    system_monitor = SystemMonitor(log_interval=5)
    latency_monitor = LatencyMonitor()

    if VIDEO_SOURCE == "camera":
        cap = cv2.VideoCapture(CAMERA_ID)
    else:
        cap = cv2.VideoCapture(str(VIDEO_PATH))
    
    if not cap.isOpened():
        camera_logger.error(
            f"Не удалось открыть видеозапись: {VIDEO_PATH}"
        )
        raise RuntimeError("Не удалось открыть видеозапись.")

    # Получаем исходную частоту кадров видео
    if VIDEO_SOURCE == "camera":

        video_fps = 30.0

    else:

        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if video_fps <= 0:
            video_fps = 25.0

    frame_interval = 1.0 / video_fps
    app_logger.info(f"Исходный FPS видео: {video_fps:.2f}")

    # Переходим к нужной секунде
    if START_SECONDS > 0:
        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            START_SECONDS * 1000
        )

    # Общие данные для потока чтения и основного потока
    shared_data = {
        "frame": None,
        "frame_number": 0,
        "capture_ms": 0
    }

    frame_lock = threading.Lock()
    stop_reading = threading.Event()
    capture_finished = threading.Event()

    # Отдельный поток читает видео с исходной скоростью
    def read_video():

        while not stop_reading.is_set():

            start_time = time.perf_counter()

            ret, frame = cap.read()

            capture_ms = (
                time.perf_counter() - start_time
            ) * 1000

            if not ret:
                capture_finished.set()
                break

            with frame_lock:
                shared_data["frame"] = frame
                shared_data["frame_number"] += 1
                shared_data["capture_ms"] = capture_ms

            # Соблюдаем исходную частоту кадров
            elapsed = time.perf_counter() - start_time
            delay = frame_interval - elapsed

            if delay > 0:
                stop_reading.wait(delay)

    reader_thread = threading.Thread(
        target=read_video,
        daemon=True
    )

    reader_thread.start()

    last_processed_frame = 0

    alert_message = ""
    alert_end_time = 0

    try:

        while True:

            # Получаем последний доступный кадр
            with frame_lock:
                if shared_data["frame"] is not None:
                    frame = shared_data["frame"].copy()
                    frame_number = shared_data["frame_number"]
                    capture_ms = shared_data["capture_ms"]
                else:
                    frame = None
                    frame_number = 0
                    capture_ms = 0

            # Если нового кадра нет, ждём
            if frame_number == last_processed_frame:

                if capture_finished.is_set():
                    break

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == ord("Q") or key == 27:
                    break

                continue

            last_processed_frame = frame_number

            # Начинаем измерение общего времени обработки
            pipeline_start = latency_monitor.start()

            # Записываем время чтения кадра
            latency_monitor.add("capture_ms", capture_ms)

            # Обнаруживаем и отслеживаем объекты
            tracks, timings = tracker.update_with_timings(frame)

            latency_monitor.add(
                "model_track_ms",
                timings["model_track_ms"]
            )

            latency_monitor.add(
                "track_conversion_ms",
                timings["track_conversion_ms"]
            )

            system_monitor.update()

            # Проверяем наличие касок и жилетов
            event_start = latency_monitor.start()

            events = ppe_engine.update(tracks)

            latency_monitor.stop("event_processing_ms", event_start)

            # Рисуем рамки вокруг объектов
            for track in tracks:

                x1 = track["x1"]
                y1 = track["y1"]
                x2 = track["x2"]
                y2 = track["y2"]

                class_name = track["class_name"]

                if class_name.lower() == "person":
                    color = (255, 0, 0)

                elif class_name.lower() in ("hardhat", "helmet"):
                    color = (0, 255, 0)

                else:
                    color = (0, 255, 255)

                label = (
                    f'{class_name} '
                    f'ID:{track["track_id"]} '
                    f'{track["confidence"]:.2f}'
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    3
                )

            # Обрабатываем события
            for index, event_data in enumerate(events):

                event_logger.warning(
                    f'Обнаружено нарушение: {event_data["event_type"]}, '
                    f'ID человека: {event_data["track_id"]}'

                )
                alert_message = "violation!"
                alert_end_time = time.time() + ALERT_DURATION
                

                person_track = next(
                    (
                        track for track in tracks
                        if track["track_id"] == event_data["track_id"]
                        and track["class_name"].lower() == "person"
                    ),
                    None
                )

                coordinates = None
                confidence = None

                if person_track is not None:
                    coordinates = {
                        "x1": person_track["x1"],
                        "y1": person_track["y1"],
                        "x2": person_track["x2"],
                        "y2": person_track["y2"]
                    }

                    confidence = person_track["confidence"]

                saved_event = Event(
                    event_type=event_data["event_type"],
                    track_id=event_data["track_id"],
                    camera_id="camera_1",
                    confidence=confidence,
                    coordinates=coordinates,
                    message=event_data["message"]
                )

                # Сначала сохраняем снимок
                snapshot_path = storage.save_snapshot(
                    saved_event,
                    frame
                )

                # Затем сохраняем JSON
                json_path = storage.save_event(saved_event)

                event_logger.info(
                    f"Событие сохранено: {saved_event.event_id}, "
                    f"JSON: {json_path}, "
                    f"Snapshot: {snapshot_path}"
                )

                print("\nНовое событие сохранено:")
                print(f"Тип: {saved_event.event_type}")
                print(f"ID: {saved_event.event_id}")
                print(f"Снимок: {snapshot_path}")
                print(f"JSON: {json_path}")

            # Показываем предупреждение, пока не истекло время
            if time.time() < alert_end_time:

                text = alert_message

                # Размер текста
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = 3

                text_size = cv2.getTextSize(
                    text,
                    font,
                    font_scale,
                    thickness
                )[0]

                text_x = (frame.shape[1] - text_size[0]) // 2
                text_y = 55

                # Красный фон
                cv2.rectangle(
                    frame,
                    (text_x - 15, text_y - text_size[1] - 15),
                    (text_x + text_size[0] + 15, text_y + 15),
                    (0, 0, 180),
                    -1
                )

                # Белый текст
                cv2.putText(
                    frame,
                    text,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness
                )

            # Показываем обработанный кадр
            cv2.imshow("PPE Detection and Tracking", frame)

            latency_monitor.stop(
                "total_pipeline_ms",
                pipeline_start
            )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q") or key == 27:
                break

    finally:

                # Выводим результаты измерения latency
        latency_monitor.print_statistics()

        # Сохраняем результаты в JSON
        latency_file = ROOT_DIR / "logs" / "ppe_latency.json"

        latency_monitor.save(latency_file)

        print(f"\nРезультаты benchmark сохранены: {latency_file}")

        stop_reading.set()
        reader_thread.join()

        cap.release()
        cv2.destroyAllWindows()

        app_logger.info("Обработка PPE-видео завершена")


if __name__ == "__main__":
    main()

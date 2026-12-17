
from pathlib import Path

import cv2

from src.tracking.tracker import Tracker


# Определяем корневую папку проекта.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Указываем путь к видео и предварительно обученной модели.
VIDEO_PATH = ROOT_DIR / "data" / "222.mp4"
MODEL_PATH = ROOT_DIR / "yolo11n.pt"


TRACKER_CONFIG = ROOT_DIR / "configs" / "botsort_reid.yaml"

tracker = Tracker(
    model_path=str(MODEL_PATH),
    confidence=0.5,
    tracker_config=str(TRACKER_CONFIG)
)

# Открываем видеофайл.
cap = cv2.VideoCapture(str(VIDEO_PATH))

# Начинаем воспроизведение с 30-й секунды
start_seconds = 30

# Переводим секунды в миллисекунды
cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)

if not cap.isOpened():
    raise RuntimeError(f"Не удалось открыть видео: {VIDEO_PATH}")

try:
    while True:
        # Последовательно читаем кадры видео.
        ret, frame = cap.read()

        if not ret:
            break

        # Получаем объекты и показатели времени обработки.
        tracks, timings = tracker.update_with_timings(frame)

        # Выводим время обработки кадра.
        print("\n--- Время обработки кадра ---")

        for name, value in timings.items():
            print(f"{name}: {value:.2f} мс")

        print(f"Количество объектов: {len(tracks)}")

        # Отображаем рамки и идентификаторы объектов.
        for track in tracks:
            x1 = track["x1"]
            y1 = track["y1"]
            x2 = track["x2"]
            y2 = track["y2"]

            class_name = track["class_name"]
            
            # Разные цвета для разных классов
            if class_name.lower() == "person":
                color = (255, 0, 0)

            else:
                color = (0, 255, 255)

            label = (
                f'{track["class_name"]} '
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
                1,
                color,
                3
            )

        cv2.imshow("ByteTrack tracking test", frame)

        # Нажми Q, чтобы завершить проверку.
        cv2.imshow("ByteTrack tracking test", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q") or key == 27:
            break

finally:
    # Освобождаем видео и закрываем окно.
    cap.release()
    cv2.destroyAllWindows()

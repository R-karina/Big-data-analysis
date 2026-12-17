
from pathlib import Path
import cv2
import yaml

from ultralytics import YOLO
from src.events.temporal import TemporalConfirm


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR / "runs" / "smoke_fire_small_experiment-3"
    / "weights" / "best.pt"
)

VIDEO_PATH = (
    ROOT_DIR / "datasets" / "smoke_fire"
    / "videos" / "video.mp4"
)

CONFIG_PATH = ROOT_DIR / "configs" / "configuration.yaml"

CONFIDENCE = 0.25


def main():
    if not MODEL_PATH.exists():
        print(f"Модель не найдена: {MODEL_PATH}")
        return

    if not VIDEO_PATH.exists():
        print(f"Видео не найдено: {VIDEO_PATH}")
        return

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    events_config = config["events"]

    n = events_config["confirmation_n"]
    m = events_config["confirmation_m"]

    print(f"Параметры подтверждения: N={n}, M={m}")

    fire_confirmer = TemporalConfirm(n=n, m=m)
    smoke_confirmer = TemporalConfirm(n=n, m=m)

    # Номера первых обнаружений
    fire_first_frame = None
    smoke_first_frame = None

    # Флаги, чтобы не выводить подтверждение повторно
    fire_reported = False
    smoke_reported = False

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("Не удалось открыть видео.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    delay = max(1, int(1000 / fps))

    frame_number = 0

    print("\nЗапущена детекция огня и дыма.")
    print("Измерение задержки активно.")
    print("Нажмите Q или ESC для завершения.\n")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Воспроизведение видео завершено.")
                break

            frame_number += 1

            results = model.predict(
                source=frame,
                conf=CONFIDENCE,
                verbose=False
            )

            boxes = results[0].boxes

            fire_detected = any(
                int(box.cls.item()) == 0
                for box in boxes
            )

            smoke_detected = any(
                int(box.cls.item()) == 1
                for box in boxes
            )

            # Запоминаем первые обнаружения
            if fire_detected and fire_first_frame is None:
                fire_first_frame = frame_number

            if smoke_detected and smoke_first_frame is None:
                smoke_first_frame = frame_number

            # Временное подтверждение
            fire_confirmed = fire_confirmer.update(fire_detected)
            smoke_confirmed = smoke_confirmer.update(smoke_detected)

            # Измеряем задержку подтверждения
            if fire_confirmed and not fire_reported:
                fire_delay = (
                    frame_number - fire_first_frame
                ) / fps

                print("FIRE: обнаружение подтверждено")
                print(f"Первый кадр: {fire_first_frame}")
                print(f"Кадр подтверждения: {frame_number}")
                print(f"Задержка: {fire_delay:.3f} сек.\n")

                fire_reported = True

            if smoke_confirmed and not smoke_reported:
                smoke_delay = (
                    frame_number - smoke_first_frame
                ) / fps

                print("SMOKE: обнаружение подтверждено")
                print(f"Первый кадр: {smoke_first_frame}")
                print(f"Кадр подтверждения: {frame_number}")
                print(f"Задержка: {smoke_delay:.3f} сек.\n")

                smoke_reported = True

            annotated_frame = frame.copy()

            # Отображаем подтверждённые обнаружения
            for box in boxes:
                class_id = int(box.cls.item())

                if class_id == 0 and not fire_confirmed:
                    continue

                if class_id == 1 and not smoke_confirmed:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf.item())
                class_name = results[0].names[class_id]

                color = (
                    (0, 0, 255)
                    if class_id == 0
                    else (255, 165, 0)
                )

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = f"{class_name}: {confidence:.2f}"

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            status = []

            if fire_confirmed:
                status.append("FIRE CONFIRMED")

            if smoke_confirmed:
                status.append("SMOKE CONFIRMED")

            if status:
                cv2.putText(
                    annotated_frame,
                    " | ".join(status),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Fire and Smoke Detection",
                annotated_frame
            )

            key = cv2.waitKey(delay) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nИзмерение задержки завершено.")

    if not fire_reported:
        print("Огонь не был подтверждён.")

    if not smoke_reported:
        print("Дым не был подтверждён.")


if __name__ == "__main__":
    main()

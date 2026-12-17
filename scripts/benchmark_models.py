
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


# Корневая папка проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Пути к моделям
pt_path = ROOT_DIR / "runs/ppe_experiment_v2-2/weights/best.pt"
onnx_path = ROOT_DIR / "runs/ppe_experiment_v2-2/weights/best.onnx"

# Папка с тестовыми изображениями
image_dir = ROOT_DIR / "datasets/ppe/images/test"

# Параметры тестирования
IMAGE_COUNT = 20
WARMUP = 1
ITERATIONS = 5

IMG_SIZE = 640
CONFIDENCE = 0.25


def main():

    # Проверяем наличие моделей
    if not pt_path.exists():
        raise FileNotFoundError(f"Модель PyTorch не найдена: {pt_path}")

    if not onnx_path.exists():
        raise FileNotFoundError(f"Модель ONNX не найдена: {onnx_path}")

    # Получаем список тестовых изображений
    images = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.png"))
    )

    if len(images) < IMAGE_COUNT:
        raise RuntimeError(
            f"Недостаточно изображений: найдено {len(images)}, "
            f"требуется {IMAGE_COUNT}"
        )

    images = images[:IMAGE_COUNT]

    print(f"Количество тестовых изображений: {len(images)}")
    print(f"Количество прогревов на изображение: {WARMUP}")
    print(f"Количество повторений: {ITERATIONS}")

    # Загружаем модели
    models = {
        "PyTorch": YOLO(str(pt_path)),
        "ONNX": YOLO(str(onnx_path))
    }

    results_summary = {}

    for name, model in models.items():

        print(f"\nТестирование {name}...")

        # Прогрев моделей
        for image_path in images:
            for _ in range(WARMUP):
                model.predict(
                    source=str(image_path),
                    imgsz=IMG_SIZE,
                    conf=CONFIDENCE,
                    verbose=False
                )

        times = []
        total_objects = 0

        # Измерение времени на всех изображениях
        for iteration in range(ITERATIONS):

            print(
                f"Повторение {iteration + 1}/{ITERATIONS}",
                end="\r"
            )

            for image_path in images:

                start = time.perf_counter()

                prediction = model.predict(
                    source=str(image_path),
                    imgsz=IMG_SIZE,
                    conf=CONFIDENCE,
                    verbose=False
                )

                end = time.perf_counter()

                elapsed_ms = (end - start) * 1000
                times.append(elapsed_ms)

                total_objects += len(prediction[0].boxes)

        # Рассчитываем показатели
        avg = np.mean(times)
        p95 = np.percentile(times, 95)
        max_time = np.max(times)
        fps = 1000 / avg

        avg_objects = total_objects / len(times)

        results_summary[name] = {
            "avg": avg,
            "p95": p95,
            "max": max_time,
            "fps": fps,
            "objects": avg_objects
        }

        print(f"\nОбработано изображений: {len(times)}")
        print(f"Среднее количество объектов: {avg_objects:.2f}")
        print(f"Среднее время: {avg:.2f} мс")
        print(f"P95: {p95:.2f} мс")
        print(f"Максимум: {max_time:.2f} мс")
        print(f"FPS: {fps:.2f}")

    # Сравнение моделей
    pt = results_summary["PyTorch"]
    onnx = results_summary["ONNX"]

    latency_improvement = (
        (pt["avg"] - onnx["avg"]) / pt["avg"]
    ) * 100

    fps_improvement = (
        (onnx["fps"] - pt["fps"]) / pt["fps"]
    ) * 100

    print("\n" + "=" * 55)
    print("СРАВНЕНИЕ PyTorch И ONNX")
    print("=" * 55)

    print(
        f"{'Показатель':<25}"
        f"{'PyTorch':>14}"
        f"{'ONNX':>14}"
    )

    print("-" * 55)

    print(
        f"{'Среднее время (мс)':<25}"
        f"{pt['avg']:>14.2f}"
        f"{onnx['avg']:>14.2f}"
    )

    print(
        f"{'P95 (мс)':<25}"
        f"{pt['p95']:>14.2f}"
        f"{onnx['p95']:>14.2f}"
    )

    print(
        f"{'Максимум (мс)':<25}"
        f"{pt['max']:>14.2f}"
        f"{onnx['max']:>14.2f}"
    )

    print(
        f"{'FPS':<25}"
        f"{pt['fps']:>14.2f}"
        f"{onnx['fps']:>14.2f}"
    )

    print("=" * 55)

    print(
        f"\nСнижение средней задержки ONNX: "
        f"{latency_improvement:.2f}%"
    )

    print(
        f"Изменение FPS ONNX: "
        f"{fps_improvement:.2f}%"
    )


if __name__ == "__main__":
    main()

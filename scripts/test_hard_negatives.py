
from pathlib import Path
from ultralytics import YOLO

# Корневая папка проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Путь к обученной модели Fire & Smoke
MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "smoke_fire_small_experiment-2"
    / "weights"
    / "best.pt"
)

# Папка с негативными изображениями
IMAGES_DIR = (
    ROOT_DIR
    / "datasets"
    / "smoke_fire"
    / "hard_negatives"
)

# Папка для сохранения результатов
OUTPUT_PROJECT = ROOT_DIR / "runs"
OUTPUT_NAME = "hard_negative_predictions"

CONFIDENCE = 0.25


def main():
    # Проверяем наличие модели
    if not MODEL_PATH.exists():
        print(f"Модель не найдена: {MODEL_PATH}")
        return

    # Получаем все изображения из папки
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_paths = [
        path
        for path in IMAGES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]

    if not image_paths:
        print("Изображения не найдены.")
        return

    print(f"Найдено изображений: {len(image_paths)}")

    # Загружаем модель
    model = YOLO(str(MODEL_PATH))

    # Запускаем проверку
    results = model.predict(
        source=[str(path) for path in image_paths],
        conf=CONFIDENCE,
        save=True,
        project=str(OUTPUT_PROJECT),
        name=OUTPUT_NAME,
        exist_ok=True
    )

    print("\nРЕЗУЛЬТАТЫ ПРОВЕРКИ")

    false_detections = 0

    for image_path, result in zip(image_paths, results):
        print(f"\nИзображение: {image_path.name}")

        if result.boxes is None or len(result.boxes) == 0:
            print("Объекты не обнаружены.")
            continue

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = result.names[class_id]

            false_detections += 1

            print(
                f"Обнаружен объект: {class_name}, "
                f"уверенность: {confidence:.2f}"
            )

    print("\nПРОВЕРКА ЗАВЕРШЕНА")
    print(f"Всего обнаружений: {false_detections}")

    if results:
        print(f"Результаты сохранены в: {results[0].save_dir}")


if __name__ == "__main__":
    main()

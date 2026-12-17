
from pathlib import Path
from ultralytics import YOLO
import random

# Определяем корневую папку проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Загружаем лучшие веса после обучения
MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "smoke_fire_small_experiment-2"
    / "weights"
    / "best.pt"
)

# Указываем папку с тестовыми изображениями
TEST_IMAGES = (
    ROOT_DIR
    / "datasets"
    / "smoke_fire"
    / "smoke_fire_small"
    / "test"
    / "images"
)

# Загружаем обученную модель
model = YOLO(str(MODEL_PATH))

# Выбираем несколько изображений для проверки
image_paths = []

for extension in ("*.png", "*.jpg", "*.jpeg"):
    image_paths.extend(TEST_IMAGES.glob(extension))

# Сортируем список и выбираем случайные пять изображений
image_paths = random.sample(
    image_paths,
    min(5, len(image_paths))
)

if not image_paths:
    print("Тестовые изображения не найдены.")
else:
    # Выполняем обнаружение объектов
    results = model.predict(
        source=[str(path) for path in image_paths],
        conf=0.25,
        save=True
    )

    # Выводим найденные объекты
    for image_path, result in zip(image_paths, results):
        print(f"\nИзображение: {image_path.name}")

        if result.boxes is None or len(result.boxes) == 0:
            print("Объекты не обнаружены.")
            continue

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = result.names[class_id]

            print(
                f"Класс: {class_name}, "
                f"уверенность: {confidence:.2f}"
            )

    print("\nПроверка модели Fire & Smoke завершена.")

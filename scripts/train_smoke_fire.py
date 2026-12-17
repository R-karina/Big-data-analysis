
from pathlib import Path

from ultralytics import YOLO


# Корневая папка проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Исходная предобученная модель YOLO11n
BASE_MODEL = ROOT_DIR / "yolo11n.pt"

# Конфигурация датасета огня и дыма
DATASET_YAML = ROOT_DIR / "configs" / "smoke_fire_small.yaml"

# Папка для результатов обучения
PROJECT_DIR = ROOT_DIR / "runs"


def main():

    # Проверяем наличие исходной модели
    if not BASE_MODEL.exists():
        raise FileNotFoundError(
            f"Не найдена исходная модель: {BASE_MODEL}"
        )

    # Проверяем наличие конфигурации датасета
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"Не найден файл датасета: {DATASET_YAML}"
        )

    # Загружаем предобученную YOLO11n
    model = YOLO(str(BASE_MODEL))

    print("Начинаем обучение модели Fire & Smoke...")
    print("Исходная модель: YOLO11n")
    print(f"Датасет: {DATASET_YAML}")
    print("Классы: Fire, Smoke")

    # Запускаем обучение
    model.train(
        data=str(DATASET_YAML),
        epochs=5,
        imgsz=640,
        batch=8,
        workers=0,
        project=str(PROJECT_DIR),
        name="smoke_fire_small_experiment",
        plots=True,
        seed=42
    )

    print("\nОбучение завершено.")
    print("Лучшая модель:")
    print(
        PROJECT_DIR
        / "smoke_fire_experiment"
        / "weights"
        / "best.pt"
    )

    print("\nПоследняя модель:")
    print(
        PROJECT_DIR
        / "smoke_fire_experiment"
        / "weights"
        / "last.pt"
    )


if __name__ == "__main__":
    main()


from pathlib import Path
from ultralytics import YOLO

# Определяем корень проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Путь к конфигурации датасета
DATASET_YAML = ROOT_DIR / "configs" / "dataset.yaml"

# Загружаем предварительно обученную модель
model = YOLO("yolo11n.pt")

# Запускаем обучение
results = model.train(
    data=str(DATASET_YAML),
    epochs=50,
    imgsz=640,
    batch=8,
    project=str(ROOT_DIR / "runs"),
    name="ppe_experiment"
)

print("Обучение завершено.")
print("Результаты сохранены в папке runs/ppe_experiment.")

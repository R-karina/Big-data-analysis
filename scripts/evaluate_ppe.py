
from pathlib import Path
from ultralytics import YOLO

# Определяем корневую папку проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Путь к лучшим весам обученной модели
MODEL_PATH = ROOT_DIR / "runs" / "ppe_experiment" / "weights" / "best.pt"

# Путь к конфигурации датасета
DATASET_YAML = ROOT_DIR / "configs" / "dataset.yaml"

# Загружаем обученную модель
model = YOLO(str(MODEL_PATH))

# Оцениваем модель на тестовой выборке
metrics = model.val(
    data=str(DATASET_YAML),
    split="test",
    imgsz=640,
    batch=8,
    plots=True,
    project=str(ROOT_DIR / "runs"),
    name="ppe_test_evaluation"
)

# Выводим основные метрики
print("\nРезультаты оценки на тестовой выборке:")
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")
print(f"Precision: {metrics.box.mp:.3f}")
print(f"Recall: {metrics.box.mr:.3f}")


from pathlib import Path
from ultralytics import YOLO
import torch

# Корневая папка проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Начальные веса YOLO11n
BASE_MODEL = ROOT_DIR / "yolo11n.pt"

# Конфигурация нового датасета
DATASET_YAML = ROOT_DIR / "configs" / "smoke_fire_v2.yaml"

# Папка для результатов обучения
PROJECT_DIR = ROOT_DIR / "runs"

# Проверка доступности MPS
if not torch.backends.mps.is_available():
    raise RuntimeError("Устройство MPS недоступно")

# Загрузка предобученной модели
model = YOLO(str(BASE_MODEL))

# Обучение
results = model.train(
    data=str(DATASET_YAML),
    epochs=20,
    imgsz=640,
    batch=8,
    workers=0,
    device="mps",
    project=str(PROJECT_DIR),
    name="smoke_fire_v2",
    plots=True,
    seed=42
)

print("Обучение завершено!")
print("Результаты сохранены в:", PROJECT_DIR / "smoke_fire_v2")

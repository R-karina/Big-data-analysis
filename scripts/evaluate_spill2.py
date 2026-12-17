
from ultralytics import YOLO

# Загружаем лучшую модель
model = YOLO(
    "runs/spill2/yolo11n_seg/weights/best.pt"
)

# Оцениваем модель на тестовой выборке
results = model.val(
    data="configs/spill2.yaml",
    split="test",
    imgsz=640,
    batch=4,
    device="mps",
    plots=True
)

print("\nОценка на тестовой выборке завершена!")
print(results.results_dict)

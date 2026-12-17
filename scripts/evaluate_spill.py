from ultralytics import YOLO

# Загружаем лучшую модель
model = YOLO(
    "runs/segment/runs/spill/yolo11n_seg/weights/best.pt"
)

# Проверяем на тестовой выборке
results = model.val(
    data="configs/spill.yaml",
    split="test",
    imgsz=640,
    batch=4,
    device="mps"
)

print(results)
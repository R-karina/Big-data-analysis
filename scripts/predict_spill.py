from ultralytics import YOLO

# Загружаем лучшую модель
model = YOLO(
    "runs/segment/runs/spill/yolo11n_seg/weights/best.pt"
)

# Запускаем предсказание на тестовых изображениях
model.predict(
    source="datasets/spill/test/images",
    imgsz=640,
    project="/Users/almirkalimulin/Desktop/4_курс/Анализ больших данных/лаба_1/runs/spill",
    conf=0.25,
    device="mps",
    save=True
)
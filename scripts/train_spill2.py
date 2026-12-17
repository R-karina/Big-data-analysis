
from ultralytics import YOLO

# Загружаем предварительно обученную модель сегментации
model = YOLO("yolo11n-seg.pt")

# Запускаем обучение
results = model.train(
    data="configs/spill2.yaml",
    epochs=15,
    imgsz=640,
    batch=1,
    device="mps",
    workers=0,
    patience=10,
    plots=False,
    project="/Users/almirkalimulin/Desktop/4_курс/Анализ больших данных/лаба_1/runs/spill2",
    name="yolo11n_seg",
    exist_ok=True
)

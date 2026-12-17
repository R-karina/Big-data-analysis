from ultralytics import YOLO

# Загружаем предварительно обученную модель
model = YOLO("yolo11n-seg.pt")

# Запускаем обучение
results = model.train(
    data="configs/spill.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    patience=10,
    plots=True,
    project="runs/spill",
    name="yolo11n_seg",
    exist_ok=True
)
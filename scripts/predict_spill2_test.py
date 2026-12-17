
from ultralytics import YOLO

# Загружаем обученную модель
model = YOLO("runs/spill2/yolo11n_seg/weights/best.pt")

# Проверяем изображения из тестовой выборки
model.predict(
    source="datasets/spill2/test/images",
    imgsz=640,
    conf=0.25,
    device="mps",
    save=True,
    project="/Users/almirkalimulin/Desktop/4_курс/Анализ больших данных/лаба_1/runs/spill2",
    name="test_predictions",
    exist_ok=True
)

print("Проверка тестовых изображений завершена!")


from ultralytics import YOLO

from .types import Detection


class Detector:
    def __init__(self, model_path: str, confidence: float = 0.5):
        # Загружаем предварительно обученную модель
        self.model = YOLO(model_path)

        # Минимальный порог уверенности детекции
        self.confidence = confidence

    def predict(self, frame) -> list[Detection]:
        # Запускаем модель на одном кадре
        result = self.model.predict(
            frame,
            conf=self.confidence,
            verbose=False
        )[0]

        # Получаем названия классов модели
        names = result.names

        # Здесь будем собирать найденные объекты
        detections: list[Detection] = []

        # Обрабатываем каждую найденную рамку
        for box in result.boxes:
            # Числовой ID класса
            cls_id = int(box.cls.item())

            # Уверенность модели
            conf = float(box.conf.item())

            # Координаты рамки: x1, y1, x2, y2
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Создаём объект с результатами обнаружения
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=str(names[cls_id]),
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2
                )
            )

        # Возвращаем список обнаруженных объектов
        return detections

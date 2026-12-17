
from pathlib import Path
from time import perf_counter

from ultralytics import YOLO


class Tracker:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        tracker_config: str = "bytetrack.yaml"
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tracker_config = tracker_config
        self.model_path = Path(model_path)

        self.stage_timings = {}

        # Подключаем измерение отдельных этапов YOLO
        self.model.add_callback(
            "on_predict_start",
            self._instrument_predictor
        )

    def _instrument_predictor(self, predictor):

        # Не устанавливаем измерители повторно
        if getattr(predictor, "_benchmark_instrumented", False):
            return

        stages = {
            "preprocess_ms": "preprocess",
            "inference_ms": "inference",
            "postprocess_ms": "postprocess"
        }

        for stage_name, method_name in stages.items():

            original_method = getattr(predictor, method_name)

            def timed_method(
                *args,
                _original=original_method,
                _stage=stage_name,
                **kwargs
            ):
                start = perf_counter()

                try:
                    return _original(*args, **kwargs)
                finally:
                    self.stage_timings[_stage] = (
                        perf_counter() - start
                    ) * 1000

            setattr(predictor, method_name, timed_method)

        predictor._benchmark_instrumented = True

    def update(self, frame) -> list[dict]:
        tracks, _ = self.update_with_timings(frame)
        return tracks

    def update_with_timings(self, frame):

        # Сбрасываем показатели предыдущего кадра
        self.stage_timings = {}

        # Измеряем общую работу YOLO и трекера
        start = perf_counter()

        result = self.model.track(
            source=frame,
            conf=self.confidence,
            tracker=self.tracker_config,
            persist=True,
            verbose=False
        )[0]

        model_track_ms = (perf_counter() - start) * 1000

        # Измеряем преобразование результатов
        start = perf_counter()

        if result.boxes is None or result.boxes.id is None:
            tracks = []
        else:
            track_ids = result.boxes.id.int().cpu().tolist()
            boxes = result.boxes.xyxy.cpu().tolist()
            class_ids = result.boxes.cls.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            names = result.names

            tracks = []

            for track_id, box, class_id, confidence in zip(
                track_ids, boxes, class_ids, confidences
            ):
                x1, y1, x2, y2 = map(int, box)

                tracks.append({
                    "track_id": int(track_id),
                    "class_id": int(class_id),
                    "class_name": str(names[class_id]),
                    "confidence": float(confidence),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

        conversion_ms = (perf_counter() - start) * 1000

        timings = {
            "model_track_ms": model_track_ms,
            "track_conversion_ms": conversion_ms,
            **self.stage_timings
        }

        print("DEBUG timings:", timings)
        return tracks, timings

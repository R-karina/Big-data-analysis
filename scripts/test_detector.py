import sys
from pathlib import Path
import cv2

Root_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Root_DIR))

from src.capture.video_source import VideoSource
from src.capture.fps_meter import FPSMeter
from src.inference.detector import Detector

video_path = Root_DIR / "data" / "видеопоток_1.mp4"

video = VideoSource(str(video_path))
fps_meter = FPSMeter()
detector = Detector("yolo11n.pt", confidence=0.5)

try:
    video.open()

    while True:
        frame = video.read()
        detections = detector.predict(frame)

        fps = fps_meter.tick()

        for detection in detections:
            cv2.rectangle(frame, (detection.x1, detection.y1), (detection.x2, detection.y2), (0, 255, 0), 2)

            label = f"{detection.class_name}: {detection.confidence:.2f}"

            cv2.putText(frame, label, (detection.x1, max(detection.y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, f"FPS: {fps:.2f}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        for detection in detections:
            print(f"Объект: {detection.class_name}, "
                  f"Уверенность: {detection.confidence:.2f},"
                  f"Координаты: ({detection.x1}, {detection.y1})"
                  f"({detection.x2}, {detection.y2})")

except (RuntimeError, cv2.error) as error:
    print(f"Error: {error}")

finally:
    video.close()
    cv2.destroyAllWindows()
    

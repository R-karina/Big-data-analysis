import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.capture.video_source import VideoSource
from src.capture.fps_meter import FPSMeter

video_path = ROOT_DIR / "data" / "видеопоток_1.mp4"

video = VideoSource(str(video_path))
fps_meter = FPSMeter()

try:
    video.open()

    while True:
        frame = video.read()
        fps = fps_meter.tick()

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Video Stream", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except (RuntimeError, cv2.error) as error:
    print(f"Error: {error}")

finally:
    video.close()
    cv2.destroyAllWindows()
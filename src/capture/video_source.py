from __future__ import annotations
import time
import cv2

# класс для работы с видеопотоком
class VideoSource:
    def __init__(self, source: str | int, reconnect_sec: float = 2.0):
        #источник видео
        self.source = source
        #время ожидания
        self.reconnect_sec = reconnect_sec
        #объект видеозахвата
        self.cap: cv2.VideoCapture | None = None

    #метод для открытия видеопотока
    def open(self) -> None:
        if self.cap is not None:

            #если объект видеозахвата уже существует, освобождаем его ресурсы
            self.cap.release()

        #открываем видеопоток с указанного источника
        self.cap = cv2.VideoCapture(self.source)

        #проверка открытия
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

    #метод для чтения одного кадра из видеопотока
    def read(self):
        if self.cap is None or not self.cap.isOpened():
            self.open()

        #получаем следующий кадр. 
        ok, frame = self.cap.read()
        if ok and frame is not None:
            return frame
        
        time.sleep(self.reconnect_sec)
        self.open()

        ok, frame = self.cap.read()

        if not ok:
            raise RuntimeError("Video stream is unavailable after reconnect")
        return frame

    #метод для завершения работы с видеопотоком
    def close(self) -> None:
        if self.cap is not None:

            #если объект видеозахвата существует, освобождаем его ресурсы
            self.cap.release()
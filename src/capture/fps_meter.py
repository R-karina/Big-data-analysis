import time
from collections import deque #очередь с ограниченной длиной
class FPSMeter:  # измеритель кадров в секунду

    #хранит время последних 30 кадров
    def __init__(self, window: int = 30): 
        self.times = deque(maxlen=window)

    def tick(self) -> float:

        #получаем текущее время и добавляем его в очередь
        now = time.perf_counter()
        self.times.append(now)


        if len(self.times) < 2:
            return 0.0

        #вычисляем разницу между первым и последним временем в очереди
        dt = self.times[-1] - self.times[0]

        #вычисляем FPS: количество интервалов / время
        return (len(self.times) - 1) / dt if dt > 0 else 0.0
from time import perf_counter
from pathlib import Path

import psutil

from src.logging.logger import monitor_logger


class SystemMonitor:

    def __init__(self, log_interval=5):
        self.log_interval = log_interval

        self.process = psutil.Process()

        self.last_log_time = perf_counter()
        self.frame_count = 0

        # Подготавливаем измерение загрузки CPU
        psutil.cpu_percent(interval=None)

    def update(self):
        # Учитываем обработанный кадр
        self.frame_count += 1

        current_time = perf_counter()
        elapsed = current_time - self.last_log_time

        # Записываем показатели раз в заданный интервал
        if elapsed >= self.log_interval:

            fps = self.frame_count / elapsed

            cpu = psutil.cpu_percent(interval=None)

            ram = (
                self.process.memory_info().rss
                / (1024 * 1024)
            )

            disk = psutil.disk_usage(
                str(Path.cwd())
            ).percent

            monitor_logger.info(
                f"CPU: {cpu:.1f}% | "
                f"RAM: {ram:.1f} MB | "
                f"Disk: {disk:.1f}% | "
                f"FPS: {fps:.2f}"
            )

            # Начинаем новый интервал измерения
            self.frame_count = 0
            self.last_log_time = current_time

from src.logging.logger import (
    app_logger,
    event_logger,
    camera_logger,
    monitor_logger
)

app_logger.info("Приложение запущено")
event_logger.warning("Обнаружен человек в контролируемой зоне")
camera_logger.error("Потеряно соединение с камерой")
monitor_logger.info("Системный мониторинг работает")

print("Проверка журналирования завершена")

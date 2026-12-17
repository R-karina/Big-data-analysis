
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logger(name: str, log_file: str) -> logging.Logger:
    """
    Создаёт журнал для записи сообщений в файл и консоль.
    """

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Не добавляем обработчики повторно
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Запись в файл с ограничением размера
    file_handler = RotatingFileHandler(
        log_dir / log_file,
        maxBytes=5_000_000,
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Вывод сообщений в консоль
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# Журнал работы приложения
app_logger = setup_logger(
    "application",
    "application.log"
)

# Журнал событий аналитики
event_logger = setup_logger(
    "events",
    "events.log"
)

# Журнал ошибок камер
camera_logger = setup_logger(
    "camera",
    "camera.log"
)

# Журнал системного мониторинга
monitor_logger = setup_logger(
    "monitoring",
    "monitoring.log"
)

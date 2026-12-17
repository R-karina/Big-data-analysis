
from pathlib import Path
import yaml

from src.events.temporal import TemporalConfirm

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "configuration.yaml"

# Читаем настройки
with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

events_config = config["events"]

n = events_config["confirmation_n"]
m = events_config["confirmation_m"]

print(f"Параметры подтверждения: N={n}, M={m}")

# Создаём временной подтверждатель
confirmer = TemporalConfirm(n=n, m=m)

# Имитация обнаружений на кадрах
detections = [True, False, True, True, False, False]

for frame_number, detected in enumerate(detections, start=1):
    confirmed = confirmer.update(detected)

    print(
        f"Кадр {frame_number}: "
        f"обнаружение={detected}, "
        f"подтверждено={confirmed}"
    )


from pathlib import Path
import json

import yaml

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.monitoring.status_storage import StatusStorage

# =========================================================
# ПУТИ К ФАЙЛАМ
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "configuration.yaml"
EVENTS_DIR = ROOT_DIR / "events"

STATUS_STORAGE = StatusStorage(
    ROOT_DIR / "logs" / "system_status.json"
)

# =========================================================
# СОЗДАНИЕ API
# =========================================================

app = FastAPI(
    title="Video Surveillance API",
    description="API системы видеонаблюдения и обнаружения событий",
    version="1.0.0"
)


# =========================================================
# РАБОТА С КОНФИГУРАЦИЕЙ
# =========================================================

def load_config():

    if not CONFIG_PATH.exists():
        return {}

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def save_config(config):

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            config,
            file,
            allow_unicode=True,
            sort_keys=False
        )


# =========================================================
# МОДЕЛИ ДЛЯ POST-ЗАПРОСОВ
# =========================================================

class ThresholdConfig(BaseModel):

    confidence: float = Field(ge=0, le=1)

    confirmation_n: int = Field(default=3, ge=1)
    confirmation_m: int = Field(default=5, ge=1)
    cooldown_sec: float = Field(default=10, ge=0)


class ZoneConfig(BaseModel):

    camera_id: str = "camera_1"

    polygon: list[tuple[float, float]] = Field(
        min_length=3
    )


# =========================================================
# GET /health
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# =========================================================
# GET /status
# =========================================================


@app.get("/status")
def get_status():
    config = load_config()
    status = STATUS_STORAGE.load()

    return {
        "api": "running",
        "camera": status.get("camera", "unknown"),
        "fps": status.get("fps"),
        "model": status.get("model"),
        "monitoring": status.get("monitoring", "not_connected"),
        "thresholds": config.get("thresholds", {}),
        "events": config.get("events", {})
    }



# =========================================================
# GET /events
# =========================================================

@app.get("/events")
def get_events():

    if not EVENTS_DIR.exists():
        return []

    events = []

    for file_path in EVENTS_DIR.rglob("event.json"):

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                event = json.load(file)

            events.append(event)

        except (OSError, json.JSONDecodeError):
            continue

    events.sort(
        key=lambda event: event.get("timestamp", ""),
        reverse=True
    )

    return events


# =========================================================
# GET /events/{event_id}
# =========================================================

@app.get("/events/{event_id}")
def get_event(event_id: str):

    if EVENTS_DIR.exists():

        for file_path in EVENTS_DIR.rglob("event.json"):

            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    event = json.load(file)

            except (OSError, json.JSONDecodeError):
                continue

            if event.get("event_id") == event_id:
                return event

    raise HTTPException(
        status_code=404,
        detail="Событие не найдено"
    )


# =========================================================
# GET /cameras
# =========================================================

@app.get("/cameras")
def get_cameras():

    config = load_config()

    zones = config.get("zones", {})

    return [
        {
            "camera_id": camera_id,
            "status": "unknown",
            "zone_configured": camera_id in zones
        }
        for camera_id in zones
    ]


# =========================================================
# POST /config/thresholds
# =========================================================

@app.post("/config/thresholds")
def update_thresholds(data: ThresholdConfig):

    config = load_config()

    config.setdefault("events", {})
    config.setdefault("thresholds", {})

    config["thresholds"]["confidence"] = data.confidence

    config["events"]["confirmation_n"] = data.confirmation_n
    config["events"]["confirmation_m"] = data.confirmation_m
    config["events"]["cooldown_sec"] = data.cooldown_sec

    save_config(config)

    return {
        "message": "Настройки порогов обновлены",
        "thresholds": config["thresholds"],
        "events": config["events"]
    }


# =========================================================
# POST /config/zones
# =========================================================

@app.post("/config/zones")
def update_zones(data: ZoneConfig):

    for x, y in data.polygon:

        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise HTTPException(
                status_code=422,
                detail="Координаты зоны должны быть от 0 до 1"
            )

    config = load_config()

    config.setdefault("zones", {})

    config["zones"][data.camera_id] = {
        "polygon": data.polygon
    }

    save_config(config)

    return {
        "message": "Настройки зоны обновлены",
        "camera_id": data.camera_id,
        "polygon": data.polygon
    }

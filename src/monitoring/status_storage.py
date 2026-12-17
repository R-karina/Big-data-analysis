
import json
from pathlib import Path


class StatusStorage:

    def __init__(self, file_path):
        self.file_path = Path(file_path)

    def save(self, data):
        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

    def load(self):
        if not self.file_path.exists():
            return {}

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, json.JSONDecodeError):
            return {}


from pathlib import Path
from ultralytics.data.utils import check_det_dataset

# Определяем корень проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Путь к конфигурации датасета
DATASET_YAML = ROOT_DIR / "configs" / "dataset.yaml"

# Проверяем конфигурацию и пути к данным
try:
    data = check_det_dataset(str(DATASET_YAML))

    print("Конфигурация датасета прочитана успешно.")
    print("Количество классов:", data["nc"])
    print("Названия классов:", data["names"])
    print("Путь к обучающей выборке:", data["train"])
    print("Путь к валидационной выборке:", data["val"])
    print("Путь к тестовой выборке:", data["test"])

except Exception as error:
    print("Не удалось проверить датасет.")
    print("Причина:", error)

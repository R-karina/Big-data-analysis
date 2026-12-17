
from pathlib import Path
from collections import Counter
import shutil


ROOT_DIR = Path(__file__).resolve().parent.parent

# Папка с исходным датасетом
SOURCE_DIR = (
    ROOT_DIR
    / "datasets"
    / "ppe_v2"
    / "source"
    / "construction-ppe"
)

# Папка для новой версии датасета
OUTPUT_DIR = ROOT_DIR / "datasets" / "ppe_v2"

# Исходные ID преобразуем в новые
CLASS_MAPPING = {
    5: 0,  # Person
    0: 1,  # helmet -> Hardhat
    2: 2,  # vest -> Safety vest
}

SOURCE_CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}


def prepare_split(split: str):
    """Копирует изображения и преобразует YOLO-разметку."""

    source_images = SOURCE_DIR / "images" / split
    source_labels = SOURCE_DIR / "labels" / split

    output_images = OUTPUT_DIR / "images" / split
    output_labels = OUTPUT_DIR / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in source_images.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    target_counts = Counter()
    ignored_counts = Counter()

    print(f"\nОбработка выборки: {split}")
    print(f"Исходных изображений: {len(image_paths)}")

    for image_path in image_paths:
        label_path = source_labels / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Не найдена разметка: {label_path}"
            )

        # Копируем исходное изображение
        shutil.copy2(
            image_path,
            output_images / image_path.name
        )

        converted_lines = []

        with open(label_path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    raise ValueError(
                        f"Неверная разметка: {label_path}, "
                        f"строка {line_number}"
                    )

                source_id = int(values[0])

                if source_id not in SOURCE_CLASSES:
                    raise ValueError(
                        f"Неизвестный класс {source_id}: {label_path}"
                    )

                # Проверяем координаты
                coordinates = list(map(float, values[1:]))

                if not all(0 <= value <= 1 for value in coordinates):
                    raise ValueError(
                        f"Некорректные координаты: {label_path}"
                    )

                if coordinates[2] <= 0 or coordinates[3] <= 0:
                    raise ValueError(
                        f"Некорректный размер рамки: {label_path}"
                    )

                # Оставляем только три нужных класса
                if source_id in CLASS_MAPPING:

                    new_id = CLASS_MAPPING[source_id]

                    converted_lines.append(
                        f"{new_id} " + " ".join(values[1:])
                    )

                    target_counts[new_id] += 1

                else:
                    ignored_counts[source_id] += 1

        # Создаём новый файл разметки
        output_label_path = (
            output_labels / f"{image_path.stem}.txt"
        )

        output_label_path.write_text(
            "\n".join(converted_lines) + (
                "\n" if converted_lines else ""
            ),
            encoding="utf-8"
        )

    print(f"Скопировано изображений: {len(image_paths)}")

    print("Новые классы:")
    print(f"Person: {target_counts[0]}")
    print(f"Hardhat: {target_counts[1]}")
    print(f"Safety vest: {target_counts[2]}")

    print("Исключённые аннотации:")
    for class_id, count in sorted(ignored_counts.items()):
        print(f"{SOURCE_CLASSES[class_id]}: {count}")


def create_dataset_yaml():
    """Создаёт конфигурацию нового датасета YOLO."""

    config_path = ROOT_DIR / "configs" / "dataset_ppe_v2.yaml"

    config_text = """path: datasets/ppe_v2

train: images/train
val: images/val

nc: 3
names:
  0: Person
  1: Hardhat
  2: Safety vest
"""

    config_path.write_text(config_text, encoding="utf-8")

    print(f"\nКонфигурация создана: {config_path}")


def main():
    for split in ("train", "val"):
        prepare_split(split)

    create_dataset_yaml()

    print("\nПодготовка нового датасета завершена.")


if __name__ == "__main__":
    main()

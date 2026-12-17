
from pathlib import Path
import random

import cv2


ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "datasets" / "ppe_v2"

SOURCE_DIR = (
    DATASET_DIR / "source" / "construction-ppe"
)

CLASS_NAMES = {
    0: "Person",
    1: "Hardhat",
    2: "Safety vest"
}

SOURCE_DIAGNOSTIC_NAMES = {
    6: "no_helmet (source)",
    11: "no_vest (source)"
}

COLORS = {
    0: (255, 0, 0),
    1: (0, 255, 0),
    2: (0, 255, 255),
    6: (0, 165, 255),
    11: (255, 0, 255)
}


def read_labels(path):
    """Читает YOLO-разметку."""

    if not path.exists():
        return []

    rows = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(values[0])
        coordinates = list(map(float, values[1:]))

        rows.append((class_id, *coordinates))

    return rows


def draw_box(image, row, name):
    """Рисует одну рамку на изображении."""

    class_id, cx, cy, width, height = row

    image_height, image_width = image.shape[:2]

    x1 = int((cx - width / 2) * image_width)
    y1 = int((cy - height / 2) * image_height)
    x2 = int((cx + width / 2) * image_width)
    y2 = int((cy + height / 2) * image_height)

    color = COLORS[class_id]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        image,
        name,
        (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def main():

    records = []

    # Читаем обучающую и валидационную выборки
    for split in ("train", "val"):

        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split

        source_label_dir = SOURCE_DIR / "labels" / split

        for image_path in sorted(image_dir.iterdir()):

            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp"
            }:
                continue

            target_rows = read_labels(
                label_dir / f"{image_path.stem}.txt"
            )

            source_rows = read_labels(
                source_label_dir / f"{image_path.stem}.txt"
            )

            target_ids = {row[0] for row in target_rows}
            source_ids = {row[0] for row in source_rows}

            records.append({
                "path": image_path,
                "split": split,
                "target_rows": target_rows,
                "source_rows": source_rows,
                "target_ids": target_ids,
                "source_ids": source_ids
            })

    # Выбираем разнообразные примеры
    categories = {
        "Все три класса присутствуют": lambda r:
            {0, 1, 2}.issubset(r["target_ids"]),

        "Есть пример отсутствия каски": lambda r:
            6 in r["source_ids"],

        "Есть пример отсутствия жилета": lambda r:
            11 in r["source_ids"],

        "Человек без положительных меток СИЗ": lambda r:
            0 in r["target_ids"]
            and 1 not in r["target_ids"]
            and 2 not in r["target_ids"]
    }

    rng = random.Random(42)
    selected = {}

    for category, condition in categories.items():

        for split, limit in (("train", 2), ("val", 1)):

            candidates = [
                record for record in records
                if record["split"] == split and condition(record)
            ]

            chosen = rng.sample(
                candidates,
                min(limit, len(candidates))
            )

            for record in chosen:
                key = record["path"]

                if key not in selected:
                    selected[key] = {
                        "record": record,
                        "categories": []
                    }

                selected[key]["categories"].append(category)

    if not selected:
        raise RuntimeError("Не удалось выбрать изображения.")

    print(f"Выбрано изображений для проверки: {len(selected)}")

    # Показываем изображения по одному
    for index, item in enumerate(selected.values(), start=1):

        record = item["record"]
        image_path = record["path"]

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Не удалось открыть: {image_path}")
            continue

        # Рисуем три целевых класса
        for row in record["target_rows"]:
            class_id = row[0]

            draw_box(
                image,
                row,
                CLASS_NAMES[class_id]
            )

        # Показываем исходные метки отсутствующей экипировки
        # только для визуальной проверки, не для обучения
        for row in record["source_rows"]:
            class_id = row[0]

            if class_id in SOURCE_DIAGNOSTIC_NAMES:
                draw_box(
                    image,
                    row,
                    SOURCE_DIAGNOSTIC_NAMES[class_id]
                )

        # Добавляем информационную полосу
        header = (
            f"{index}/{len(selected)} | "
            f"{record['split']} | {image_path.name}"
        )

        category_text = " | ".join(item["categories"])

        image = cv2.copyMakeBorder(
            image,
            65, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(35, 35, 35)
        )

        cv2.putText(
            image,
            header,
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            category_text[:100],
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Уменьшаем большие изображения для отображения
        height, width = image.shape[:2]
        scale = min(1.0, 1200 / max(width, height))

        if scale < 1:
            image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale
            )

        cv2.imshow("PPE dataset inspection", image)

        print(f"\nИзображение {index}: {image_path.name}")
        print("Категории:", category_text)
        print("N — следующее изображение, Q — выход")

        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

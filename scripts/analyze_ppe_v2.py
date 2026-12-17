
from pathlib import Path
from collections import Counter, defaultdict

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    ROOT_DIR / "datasets" / "ppe_v2"
    / "source" / "construction-ppe"
)

# Исходные ID классов из data.yaml
CLASS_NAMES = {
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
    11: "no_vest"
}

SPLITS = ["train", "val"]


def analyze_split(split):
    label_dir = DATASET_DIR / "labels" / split
    image_dir = DATASET_DIR / "images" / split

    annotation_counts = Counter()
    images_with_class = defaultdict(set)

    label_files = sorted(label_dir.glob("*.txt"))

    empty_labels = 0
    invalid_lines = 0
    image_without_label = 0

    image_stems = {
        path.stem
        for path in image_dir.iterdir()
        if path.is_file()
    }

    print(f"\n===== {split.upper()} =====")
    print(f"Изображений: {len(image_stems)}")
    print(f"Файлов разметки: {len(label_files)}")

    for label_path in label_files:
        if label_path.stem not in image_stems:
            image_without_label += 1

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if not any(line.strip() for line in lines):
            empty_labels += 1

        for line in lines:
            if not line.strip():
                continue

            values = line.split()

            if len(values) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(values[0])
                coords = list(map(float, values[1:]))
            except ValueError:
                invalid_lines += 1
                continue

            if class_id not in CLASS_NAMES:
                invalid_lines += 1
                continue

            if not all(0 <= value <= 1 for value in coords):
                invalid_lines += 1
                continue

            if coords[2] <= 0 or coords[3] <= 0:
                invalid_lines += 1
                continue

            annotation_counts[class_id] += 1
            images_with_class[class_id].add(label_path.stem)

    print("\nРаспределение классов:")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_id:2} | {class_name:12} | "
            f"объектов: {annotation_counts[class_id]:5} | "
            f"изображений: {len(images_with_class[class_id]):4}"
        )

    print(f"\nПустых файлов разметки: {empty_labels}")
    print(f"Ошибочных строк разметки: {invalid_lines}")
    print(f"Разметок без соответствующего изображения: {image_without_label}")

    return annotation_counts


def main():
    total_counts = Counter()

    for split in SPLITS:
        counts = analyze_split(split)
        total_counts.update(counts)

    print("\n===== ОБЩИЙ РЕЗУЛЬТАТ =====")

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_name:12} — "
            f"{total_counts[class_id]} объектов"
        )


if __name__ == "__main__":
    main()

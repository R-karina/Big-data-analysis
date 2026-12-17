
import random
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = (
    ROOT_DIR
    / "datasets"
    / "smoke_fire"
    / "source"
    / "Fire-and-Smoke-Detection-Dataset"
    / "dataset"
)

OUTPUT_DIR = ROOT_DIR / "datasets" / "smoke_fire" / "smoke_fire_small"

TRAIN_SIZE = 800
SEED = 42


def main():
    random.seed(SEED)

    images_dir = SOURCE_DIR / "train" / "images"
    labels_dir = SOURCE_DIR / "train" / "labels"

    output_images = OUTPUT_DIR / "train" / "images"
    output_labels = OUTPUT_DIR / "train" / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = [
        path for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and (labels_dir / f"{path.stem}.txt").exists()
    ]

    if len(images) < TRAIN_SIZE:
        raise ValueError("В исходной выборке недостаточно изображений")

    selected_images = random.sample(images, TRAIN_SIZE)

    for image_path in selected_images:
        label_path = labels_dir / f"{image_path.stem}.txt"

        shutil.copy2(image_path, output_images / image_path.name)
        shutil.copy2(label_path, output_labels / label_path.name)

    for split in ["valid", "test"]:
        source_images = SOURCE_DIR / split / "images"
        source_labels = SOURCE_DIR / split / "labels"

        target_images = OUTPUT_DIR / split / "images"
        target_labels = OUTPUT_DIR / split / "labels"

        shutil.copytree(source_images, target_images, dirs_exist_ok=True)
        shutil.copytree(source_labels, target_labels, dirs_exist_ok=True)

        print(f"{split}: скопированы изображения и разметка")

    print("Подготовка завершена!")
    print(f"Выбрано изображений: {len(selected_images)}")
    print(f"Папка с выборкой: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

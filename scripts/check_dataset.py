
from pathlib import Path

# Путь к корню проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Папки с изображениями и разметкой
DATASET_DIR = ROOT_DIR / "datasets" / "ppe"

# Поддерживаемые форматы изображений
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def check_split(split_name):
    # Пути к изображениям и разметке
    images_dir = DATASET_DIR / "images" / split_name
    labels_dir = DATASET_DIR / "labels" / split_name

    if not images_dir.exists() or not labels_dir.exists():
        print(f"\n{split_name}: папки не найдены")
        return

    # Получаем список изображений
    images = [
        file for file in images_dir.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    # Получаем список текстовых файлов разметки
    labels = list(labels_dir.glob("*.txt"))

    # Имена файлов без расширений
    image_names = {file.stem for file in images}
    label_names = {file.stem for file in labels}

    # Ищем изображения без соответствующей разметки
    missing_labels = image_names - label_names

    # Ищем разметку без соответствующего изображения
    missing_images = label_names - image_names

    print(f"\nВыборка: {split_name}")
    print(f"Изображений: {len(images)}")
    print(f"Файлов разметки: {len(labels)}")
    print(f"Изображений без файла разметки: {len(missing_labels)}")
    print(f"Файлов разметки без изображения: {len(missing_images)}")

    if missing_labels:
        print("Примеры изображений без разметки:")
        for name in sorted(missing_labels)[:5]:
            print(f"  {name}")

    if missing_images:
        print("Примеры файлов разметки без изображения:")
        for name in sorted(missing_images)[:5]:
            print(f"  {name}")


# Проверяем все три выборки
for split in ["train", "val", "test"]:
    check_split(split)


from pathlib import Path

splits = ["train", "val", "test"]

for split in splits:
    label_dir = Path(f"datasets/spill/{split}/labels")

    total = 0
    empty = 0
    valid = 0
    errors = []

    for path in label_dir.glob("*.txt"):
        total += 1
        content = path.read_text(encoding="utf-8").strip()

        if not content:
            empty += 1
            continue

        for line_number, line in enumerate(content.splitlines(), 1):
            values = line.split()

            try:
                class_id = int(values[0])
                coords = [float(x) for x in values[1:]]

                if class_id != 0:
                    raise ValueError("Неверный ID класса")

                if len(coords) < 6 or len(coords) % 2 != 0:
                    raise ValueError("Неверное количество координат")

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Координаты вне диапазона 0–1")

            except (ValueError, IndexError) as error:
                errors.append(f"{path.name}, строка {line_number}: {error}")

        if not any(path.name in error for error in errors):
            valid += 1

    print(f"\n===== {split.upper()} =====")
    print("Всего файлов:", total)
    print("Пустых файлов:", empty)
    print("Корректных файлов:", valid)
    print("Ошибок:", len(errors))

    for error in errors[:10]:
        print(error)

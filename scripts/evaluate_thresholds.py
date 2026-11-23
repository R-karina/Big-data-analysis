
from pathlib import Path
import csv

from ultralytics import YOLO


# Определяем корневую папку проекта
ROOT_DIR = Path(__file__).resolve().parent.parent

# Указываем путь к обученной модели
MODEL_PATH = ROOT_DIR / "runs" / "ppe_experiment" / "weights" / "best.pt"

# Папки с тестовыми изображениями и разметкой
IMAGE_DIR = ROOT_DIR / "datasets" / "ppe" / "images" / "test"
LABEL_DIR = ROOT_DIR / "datasets" / "ppe" / "labels" / "test"

# Класс Person имеет номер 0
PERSON_CLASS_ID = 0

# Пороги уверенности для трёх экспериментов
CONFIDENCE_THRESHOLDS = [0.30, 0.50, 0.70]

# Минимальное пересечение рамок для правильного совпадения
IOU_THRESHOLD = 0.5

# Размер изображения при обработке
IMAGE_SIZE = 640


def calculate_iou(box1, box2):
    """
    Вычисляет IoU — степень пересечения двух рамок.
    """

    # Определяем координаты области пересечения
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Площадь пересечения
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # Площади исходных рамок
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    # Объединённая площадь
    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


def read_person_labels(label_path, image_width, image_height):
    """
    Читает разметку YOLO и возвращает рамки людей
    в координатах изображения.
    """

    if not label_path.exists():
        raise FileNotFoundError(
            f"Не найден файл разметки: {label_path}"
        )

    person_boxes = []

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            # Оставляем только класс Person
            if class_id != PERSON_CLASS_ID:
                continue

            center_x, center_y, width, height = map(float, values[1:])

            # Переводим нормированные координаты YOLO
            # в координаты изображения
            x1 = (center_x - width / 2) * image_width
            y1 = (center_y - height / 2) * image_height
            x2 = (center_x + width / 2) * image_width
            y2 = (center_y + height / 2) * image_height

            person_boxes.append((x1, y1, x2, y2))

    return person_boxes


def match_detections(predicted_boxes, true_boxes):
    """
    Сопоставляет обнаруженные рамки с правильной разметкой.
    Одна размеченная рамка может соответствовать только
    одному обнаружению.
    """

    matches = []

    # Рассчитываем IoU для всех пар рамок
    for pred_index, pred_box in enumerate(predicted_boxes):
        for true_index, true_box in enumerate(true_boxes):
            iou = calculate_iou(pred_box, true_box)

            if iou >= IOU_THRESHOLD:
                matches.append((iou, pred_index, true_index))

    # Сначала рассматриваем пары с наибольшим IoU
    matches.sort(reverse=True)

    used_predictions = set()
    used_true_boxes = set()

    for iou, pred_index, true_index in matches:
        if pred_index in used_predictions:
            continue

        if true_index in used_true_boxes:
            continue

        used_predictions.add(pred_index)
        used_true_boxes.add(true_index)

    # Считаем правильные, лишние и пропущенные обнаружения
    true_positive = len(used_predictions)
    false_positive = len(predicted_boxes) - true_positive
    false_negative = len(true_boxes) - len(used_true_boxes)

    return true_positive, false_positive, false_negative


def evaluate_threshold(model, image_paths, threshold):
    """
    Проверяет модель при заданном пороге confidence
    и рассчитывает Precision, Recall и F1.
    """

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Запускаем модель на всех тестовых изображениях
    results = model.predict(
        source=[str(path) for path in image_paths],
        conf=threshold,
        classes=[PERSON_CLASS_ID],
        imgsz=IMAGE_SIZE,
        verbose=False,
        stream=True
    )

    for result in results:
        # Получаем размеры исходного изображения
        image_height, image_width = result.orig_shape

        # Определяем файл разметки для текущего изображения
        image_path = Path(result.path)
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        # Читаем правильные рамки людей
        true_boxes = read_person_labels(
            label_path,
            image_width,
            image_height
        )

        # Получаем рамки, обнаруженные моделью
        predicted_boxes = []

        if result.boxes is not None:
            predicted_boxes = [
                tuple(map(float, box))
                for box in result.boxes.xyxy.cpu().tolist()
            ]

        # Сопоставляем обнаружения с правильной разметкой
        tp, fp, fn = match_detections(
            predicted_boxes,
            true_boxes
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Рассчитываем Precision
    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    # Рассчитываем Recall
    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    # Рассчитываем F1-score
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "confidence": threshold,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


def main():
    # Проверяем наличие необходимых файлов и папок
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Папка изображений не найдена: {IMAGE_DIR}")

    # Находим все тестовые изображения
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in image_extensions
    )

    if not image_paths:
        raise RuntimeError("В тестовой папке нет изображений.")

    print(f"Количество тестовых изображений: {len(image_paths)}")

    # Загружаем обученную модель
    model = YOLO(str(MODEL_PATH))

    print("Названия классов модели:", model.names)
    print("\nНачинаем эксперименты...\n")

    all_results = []

    # Последовательно проверяем три порога
    for threshold in CONFIDENCE_THRESHOLDS:
        print(f"Эксперимент: confidence = {threshold:.2f}")

        metrics = evaluate_threshold(
            model,
            image_paths,
            threshold
        )

        all_results.append(metrics)

        print(f"TP: {metrics['TP']}")
        print(f"FP: {metrics['FP']}")
        print(f"FN: {metrics['FN']}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall: {metrics['Recall']:.4f}")
        print(f"F1-score: {metrics['F1']:.4f}")
        print("-" * 40)

    # Сохраняем результаты в CSV
    output_dir = ROOT_DIR / "runs" / "threshold_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "threshold_results.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "confidence", "TP", "FP", "FN",
                "Precision", "Recall", "F1"
            ],
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\nВсе эксперименты завершены.")
    print(f"Результаты сохранены: {output_file}")


if __name__ == "__main__":
    main()

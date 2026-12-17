
import cv2
import numpy as np


def bottom_center(det) -> tuple[int, int]:
    """
    Возвращает нижнюю центральную точку рамки объекта.

    Поддерживает Detection и словарь от Tracker.
    """

    # Проверяем, передан ли словарь
    if isinstance(det, dict):
        x1 = det["x1"]
        x2 = det["x2"]
        y2 = det["y2"]

    # Если передан объект Detection
    else:
        x1 = det.x1
        x2 = det.x2
        y2 = det.y2

    # Вычисляем нижнюю центральную точку
    return ((x1 + x2) // 2, y2)


def point_in_polygon(
    point: tuple[int, int],
    polygon_px: list[tuple[int, int]]
) -> bool:
    """
    Проверяет, находится ли точка внутри полигона
    или на его границе.
    """

    # Преобразуем координаты вершин полигона в массив NumPy
    contour = np.array(polygon_px, dtype=np.int32)

    # Проверяем положение точки относительно полигона
    return cv2.pointPolygonTest(contour, point, False) >= 0

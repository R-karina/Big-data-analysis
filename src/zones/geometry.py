
import cv2
import numpy as np


def bottom_center(det) -> tuple[int, int]:
    """
    Возвращает нижнюю центральную точку рамки объекта.

    det — объект Detection с координатами x1, y1, x2, y2.
    """
    return ((det.x1 + det.x2) // 2, det.y2)


def point_in_polygon(
    point: tuple[int, int],
    polygon_px: list[tuple[int, int]]) -> bool:
    """
    Проверяет, находится ли точка внутри полигона
    или на его границе.

    point — координаты проверяемой точки.
    polygon_px — список вершин полигона в пикселях.
    """
    contour = np.array(polygon_px, dtype=np.int32)

    return cv2.pointPolygonTest(contour, point, False) >= 0

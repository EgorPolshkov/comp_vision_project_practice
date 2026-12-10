"""Предобработка изображений: вырезание областей и улучшение контраста.
"""

from __future__ import annotations

import cv2
import numpy as np


# 1. Crop по bbox с padding
def crop_by_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: int = 4,
) -> np.ndarray | None:
    """Вырезает прямоугольник из изображения с отступом.

    Args:
        image: исходное BGR-изображение (H, W, 3).
        bbox: (x1, y1, x2, y2) в пикселях.
        padding: сколько пикселей добавить со всех сторон.

    Returns:
        Кроп BGR или None, если bbox некорректен / кроп пустой.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    # Приводим к int и разворачиваем, если координаты перепутаны
    x1, x2 = sorted((int(x1), int(x2)))
    y1, y2 = sorted((int(y1), int(y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    # Padding и клиппинг по границам кадра
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


# 2. CLAHE — контраст для бликующего металла
def apply_clahe(
    image_bgr: np.ndarray,
    clip_limit: float = 1.5,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Улучшает локальный контраст через CLAHE.

    Работает в LAB-пространстве: применяем только к каналу L (яркость),
    чтобы не искажать цвета. Это критично для металла, где блики «выжигают»
    половину кадра.

    Args:
        image_bgr: BGR-изображение.
        clip_limit: порог отсечения гистограммы (2.0 — безопасный старт).
        tile_grid: размер сетки блоков CLAHE.

    Returns:
        BGR-изображение с улучшенным контрастом.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l)

    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


# 3. Комбинированный пайплайн для одного crop'а
def prepare_crop(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: int = 4,
    use_clahe: bool = True,
) -> np.ndarray | None:
    """Crop + CLAHE в один вызов — то, что нужно 90% потребителей модуля."""
    crop = crop_by_bbox(image, bbox, padding=padding)
    if crop is None:
        return None
    if use_clahe:
        crop = apply_clahe(crop)
    return crop


# 4. Утилиты валидации
def is_valid_bbox(bbox, image_shape: tuple[int, int]) -> bool:
    """Проверяет, что bbox ненулевой и хотя бы частично попадает в кадр."""
    if bbox is None or len(bbox) != 4:
        return False
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return False
    h, w = image_shape
    return not (x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h)

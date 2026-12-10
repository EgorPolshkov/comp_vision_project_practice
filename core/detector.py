"""Обёртка над YOLO11-seg / YOLOv8-seg.

Задача модуля: принять BGR-кадр, вернуть список детекций в едином формате.
Никакой логики crop, визуализации или декодирования здесь нет.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO


class Detector:
    """Тонкая обёртка над ultralytics.YOLO с фильтрацией мусорных боксов."""

    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.25,
        min_bbox_area_px: int = 25,
        device: str = "cpu",
    ):
        """
        Args:
            weights_path: путь к .pt-файлу. Если файла нет — ultralytics
                скачает его по имени в cwd, после чего мы переместим в models/.
            conf_threshold: минимальная уверенность детекции.
            min_bbox_area_px: минимальная площадь бокса. Всё меньше — отсекаем
                как шум (мелкие ложные срабатывания на бликах).
            device: "cpu" или "cuda:0".
        """
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.min_bbox_area_px = min_bbox_area_px
        self.device = device
        self.model = self._load_model()

    def _load_model(self) -> YOLO:
        """Загружает веса; при отсутствии — скачивает через ultralytics."""
        if not self.weights_path.exists():
            # Передаём только имя файла — ultralytics скачает в cwd
            temp = YOLO(self.weights_path.name)
            src = Path(getattr(temp, "ckpt_path", self.weights_path.name))
            if src.exists() and src.resolve() != self.weights_path.resolve():
                self.weights_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(self.weights_path))
        return YOLO(str(self.weights_path))

    def detect(self, image_bgr, class_filter: list[str] | None = None) -> list[dict]:
        """Возвращает список детекций.

        Args:
            image_bgr: numpy-массив (H, W, 3), BGR.
            class_filter: если задан — оставляем только эти классы
                (например, ["qr", "datamatrix"] после дообучения).

        Returns:
            Список словарей:
                {
                    "bbox": (x1, y1, x2, y2),   # int, в координатах исходного кадра
                    "class_name": str,
                    "conf": float,
                    "mask_polygon": np.ndarray | отсутствует  # (N, 2) если модель -seg
                }
        """
        results = self.model.predict(
            image_bgr,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )

        detections: list[dict] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Отсекаем мусорные боксы
                if (x2 - x1) * (y2 - y1) < self.min_bbox_area_px:
                    continue

                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]

                if class_filter and cls_name not in class_filter:
                    continue

                item = {
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "class_name": cls_name,
                    "conf": float(box.conf[0]),
                }

                # Маски есть только у -seg моделей
                if r.masks is not None and i < len(r.masks.xy):
                    item["mask_polygon"] = r.masks.xy[i]

                detections.append(item)

        return detections

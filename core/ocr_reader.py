"""Распознавание текста и клейм через PaddleOCR 3.x.

Поддерживает два режима работы:
1. read_crop() — прямое распознавание готового кропа (без детекции текста)
   через нативный класс TextRecognition с вашей дообученной моделью.
2. read() — поиск + распознавание текста (если на вход подан полный кадр).
"""

from __future__ import annotations

import os
import numpy as np


class OCRReader:
    """Обёртка над PaddleOCR 3.x с ленивой инициализацией."""

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        min_conf: float = 0.3,  # для клейм на металле оптимально 0.3–0.4
        rec_model_dir: str | None = "models/stamp_rec",
    ):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.min_conf = min_conf
        self.rec_model_dir = rec_model_dir
        self._ocr = None          # полный пайплайн (det + rec) для целых кадров
        self._rec_only = None     # быстрый распознаватель только для кропов (rec)

    def _has_custom_model(self) -> bool:
        return bool(self.rec_model_dir and os.path.exists(self.rec_model_dir))

    def _ensure_rec_loaded(self):
        """Загружает ТОЛЬКО модель распознавания (для кропов клейм)."""
        if self._rec_only is None:
            from paddleocr import TextRecognition

            kwargs = {}
            if self._has_custom_model():
                kwargs["model_name"] = "en_PP-OCRv4_mobile_rec"
                kwargs["model_dir"] = os.path.abspath(self.rec_model_dir)
            else:
                kwargs["model_name"] = "en_PP-OCRv4_mobile_rec"

            self._rec_only = TextRecognition(**kwargs)

    def _ensure_full_loaded(self):
        """Загружает полный пайплайн (det + rec) для поиска текста на большом кадре."""
        if self._ocr is None:
            from paddleocr import PaddleOCR

            kwargs = dict(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=self.use_angle_cls,
            )
            if self._has_custom_model():
                kwargs["text_recognition_model_name"] = "en_PP-OCRv4_mobile_rec"
                kwargs["text_recognition_model_dir"] = os.path.abspath(self.rec_model_dir)

            self._ocr = PaddleOCR(**kwargs)

    def read_crop(self, image_bgr: np.ndarray) -> list[dict]:
        """Распознать текст напрямую на вырезанном кропе (без детекции текста)."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        self._ensure_rec_loaded()
        h, w = image_bgr.shape[:2]

        result = self._rec_only.predict(image_bgr)
        stamps: list[dict] = []

        for page in result or []:
            data = page.json if hasattr(page, "json") else page
            if isinstance(data, dict) and isinstance(data.get("res"), dict):
                data = data["res"]

            if isinstance(data, dict) and "rec_text" in data:
                text = str(data.get("rec_text", "")).strip()
                conf = float(data.get("rec_score", 0.0))
                if text and conf >= self.min_conf:
                    stamps.append({
                        "text": text,
                        "conf": conf,
                        "bbox": (0, 0, w, h),
                    })

        return stamps

    def read(self, image_bgr: np.ndarray) -> list[dict]:
        """Распознать текст на изображении.

        Если картинка вытянутая/небольшая (похожа на готовый кроп строки) —
        сразу читает через read_crop(). Иначе пробует полный OCR.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        # Эвристика: если картинка похожа на кроп клейма (высота < 250px или ширина > высоты в 2.5+ раза)
        if h < 250 or (w / max(h, 1)) >= 2.2:
            res = self.read_crop(image_bgr)
            if res:
                return res

        # Иначе запускаем полный детектор + распознаватель
        self._ensure_full_loaded()
        result = self._ocr.predict(image_bgr)
        raw_lines = self._normalize_result(result)

        stamps: list[dict] = []
        for line in raw_lines:
            text = line["text"].strip()
            if not text or line["conf"] < self.min_conf:
                continue
            stamps.append(line)

        # Fallback: если полный детектор ничего не нашёл (например, кроп обрезан вплотную),
        # пробуем прочитать весь кадр как единый кроп!
        if not stamps:
            stamps = self.read_crop(image_bgr)

        return stamps

    def read_multi_lang(
        self,
        image_bgr: np.ndarray,
        langs: tuple[str, ...] = ("en", "ru"),
    ) -> list[dict]:
        """Если подключена своя модель — читает ей, иначе перебирает языки."""
        if self._has_custom_model():
            return self.read(image_bgr)

        best_result: list[dict] = []
        best_score = 0.0
        for lang in langs:
            if lang != self.lang:
                self.lang = lang
                self._ocr = None
            lines = self.read(image_bgr)
            score = sum(l["conf"] for l in lines) if lines else 0.0
            if score > best_score:
                best_score = score
                best_result = lines
        return best_result

    @staticmethod
    def _normalize_result(result) -> list[dict]:
        """Приводит ответ PaddleOCR к единому формату."""
        lines: list[dict] = []
        if not result:
            return lines

        page = result[0] if isinstance(result, list) else result
        data = None
        if hasattr(page, "json"):
            try:
                data = page.json
            except Exception:
                data = None
        if data is None and isinstance(page, dict):
            data = page
        if data is None:
            try:
                data = dict(page)
            except Exception:
                return lines

        if isinstance(data, dict) and isinstance(data.get("res"), dict):
            data = data["res"]

        if isinstance(data, dict) and "rec_texts" in data:
            texts = data.get("rec_texts", []) or []
            scores = data.get("rec_scores", []) or []
            polys = data.get("rec_polys", []) or []
            boxes = data.get("rec_boxes", []) or []
            for i, text in enumerate(texts):
                conf = float(scores[i]) if i < len(scores) else 0.0
                bbox = (0, 0, 0, 0)
                try:
                    if i < len(boxes) and boxes[i] is not None:
                        b = np.array(boxes[i]).flatten()
                        if b.size >= 4:
                            bbox = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                    elif i < len(polys) and polys[i] is not None:
                        poly = np.array(polys[i])
                        if poly.size >= 4:
                            xs, ys = poly[:, 0], poly[:, 1]
                            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                except Exception:
                    pass
                lines.append({"text": str(text), "conf": conf, "bbox": bbox})
        return lines

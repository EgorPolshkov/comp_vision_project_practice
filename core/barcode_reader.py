"""Декодирование QR / DataMatrix / штрихкодов через zxing-cpp.

Не детектирует коды (это работа detector.py) — только читает то, что видит.
Умеет работать как с кропом, так и с полным кадром (fallback).
"""

from __future__ import annotations

import numpy as np
import zxingcpp


# Человекочитаемые имена форматов вместо "QRCode" → "QR"
_FORMAT_DISPLAY = {
    "QRCode": "QR",
    "DataMatrix": "DataMatrix",
    "Code128": "Code128",
    "Code39": "Code39",
    "Code93": "Code93",
    "EAN13": "EAN-13",
    "EAN8": "EAN-8",
    "PDF417": "PDF417",
    "Aztec": "Aztec",
    "UPCA": "UPC-A",
    "UPCE": "UPC-E",
}

# Какие форматы интересуют промышленное зрение (по ТЗ)
_INDUSTRIAL_FORMATS = {"QR", "DataMatrix", "Code128", "Code39", "PDF417"}


class BarcodeReader:
    """Обёртка над zxing-cpp с единым форматом ответа."""

    def __init__(self, only_industrial: bool = False):
        """
        Args:
            only_industrial: если True — отбрасывать форматы, не входящие
                в промышленный набор (QR, DataMatrix, Code128, ...).
                Для демо обычно False, чтобы видеть всё, что нашлось.
        """
        self.only_industrial = only_industrial

    # Публичные методы
    def decode(self, image_bgr: np.ndarray) -> list[dict]:
        """Декодировать коды на переданном изображении (кроп или кадр).

        Параметры zxing по умолчанию разумны: try_rotate и try_downscale
        включены — это помогает для повёрнутых и мелких кодов.
        """
        try:
            results = zxingcpp.read_barcodes(image_bgr)
        except Exception as e:
            print(f"[barcode_reader] decode error: {e}")
            return []
        return self._to_dicts(results)

    def decode_full_frame(self, image_bgr: np.ndarray) -> list[dict]:
        """Усиленный режим для полного кадра.

        Включает try_invert (для кодов на тёмном фоне) и пониженный порог.
        Чуть медленнее, но именно этот режим спасает демо, когда YOLO
        не нашёл регион кода.
        """
        results = None
        try:
            # Современный API zxing-cpp 2.x/3.x
            results = zxingcpp.read_barcodes(
                image_bgr,
                try_rotate=True,
                try_downscale=True,
                try_invert=True,
            )
        except TypeError:
            # Fallback для старых версий API
            try:
                results = zxingcpp.read_barcodes(image_bgr)
            except Exception as e:
                print(f"[barcode_reader] full_frame error: {e}")
                return []
        except Exception as e:
            print(f"[barcode_reader] full_frame error: {e}")
            return []
        return self._to_dicts(results)

    def decode_region(
        self,
        image_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        padding: int = 8,
    ) -> list[dict]:
        """Декодировать код из региона, заданного bbox.

        Удобно, когда YOLO уже нашёл зону кода и надо только прочитать.
        Padding больше, чем для дефектов (8px), потому что zxing плохо
        читает коды, обрезанные по самому краю.
        """
        from utils.image_prep import crop_by_bbox

        # CLAHE для баркодов НЕ применяем — она усиливает шум и мешает
        crop = crop_by_bbox(image_bgr, bbox, padding=padding)
        if crop is None:
            return []
        return self.decode(crop)

    def decode_with_rotations(self, image_bgr: np.ndarray, angles: tuple = (0, 45, 90, 135, 180, 225, 270, 315)) -> list[dict]:
        """Пробует декодировать изображение при разных углах поворота.
        
        Помогает для кодов, ориентированных под углами, кратными 45°,
        которые zxing-cpp может пропускать.
        """
        import cv2  # локальный импорт, чтобы не тянуть зависимость на уровне модуля
        for angle in angles:
            if angle == 0:
                rotated = image_bgr
            else:
                h, w = image_bgr.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image_bgr, M, (w, h), borderValue=(255, 255, 255))
            codes = self.decode(rotated)
            if codes:
                return codes
        return []

    # Внутренние утилиты
    def _to_dicts(self, results) -> list[dict]:
        out: list[dict] = []
        for r in results or []:
            fmt = self._format_name(r)
            if self.only_industrial and fmt not in _INDUSTRIAL_FORMATS:
                continue

            item = {
                "type": fmt,
                "data": r.text or "",
                "readable": True,
            }

            # Опционально: позиция (для отрисовки рамки кода)
            try:
                if hasattr(r, "position") and r.position:
                    item["position"] = [(int(p.x), int(p.y)) for p in r.position]
            except Exception:
                pass

            out.append(item)
        return out
    
    @staticmethod
    def _format_name(barcode) -> str:
        """Извлекает человекочитаемое имя формата из Barcode."""
        try:
            raw = str(barcode.format)
        except Exception:
            return "Unknown"
        # На случай, если вернётся "BarcodeFormat.QRCode" вместо "QRCode"
        if "." in raw:
            raw = raw.split(".")[-1]
        return _FORMAT_DISPLAY.get(raw, raw)
    
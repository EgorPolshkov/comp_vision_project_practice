"""Оркестратор: маршрутизирует кадр по модулям согласно режиму.

Не содержит CV-логики — только вызовы detector / barcode_reader / ocr_reader
и сборка результата по контракту из ТЗ.
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

import config
from core.barcode_reader import BarcodeReader
from core.detector import Detector
from core.ocr_reader import OCRReader
from utils.image_prep import prepare_crop


ModeType = Literal["defect", "marking", "complex"]
OcrScope = Literal["auto", "regions", "full", "none"]


class InspectionPipeline:
    """Собирает defect_detector + marking_detector + barcode_reader + ocr_reader."""

    def __init__(
        self,
        defect_detector: Detector,
        marking_detector: Detector,
        barcode_reader: BarcodeReader,
        ocr_reader: OCRReader,
        max_defect_area_px: int = config.MAX_DEFECT_AREA_PX,
        max_single_defect_area_px: int = config.MAX_SINGLE_DEFECT_AREA_PX,
        require_marking: bool = config.REQUIRE_MARKING_PRESENCE,
        strict_defect_classes: bool = True,
    ):
        self.defect_detector = defect_detector
        self.marking_detector = marking_detector
        self.barcode_reader = barcode_reader
        self.ocr_reader = ocr_reader
        self.max_defect_area_px = max_defect_area_px
        self.max_single_defect_area_px = max_single_defect_area_px
        self.require_marking = require_marking
        self.strict_defect_classes = strict_defect_classes


    # Публичный контракт
    def process_image(
        self,
        image_bgr: np.ndarray,
        mode: ModeType,
        ocr_scope: OcrScope = "auto",
    ) -> dict:
        """Единая точка входа.

        Args:
            image_bgr: BGR-кадр.
            mode: "defect" | "marking" | "complex".
            ocr_scope: где запускать OCR —
                "auto"    — по регионам YOLO, fallback на полный кадр;
                "regions" — только по регионам YOLO;
                "full"    — всегда полный кадр;
                "none"    — не запускать OCR (быстро).

        Returns:
            Словарь по контракту из ТЗ + расширения для UI.
        """
        if image_bgr is None or image_bgr.size == 0:
            return self._empty_result(mode, "Пустое изображение")

        t0 = time.perf_counter()

        if mode == "defect":
            result = self._run_defect(image_bgr)
        elif mode == "marking":
            result = self._run_marking(image_bgr, ocr_scope=ocr_scope)
        elif mode == "complex":
            result = self._run_complex(image_bgr, ocr_scope=ocr_scope)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        result["mode"] = mode
        result["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result["image_shape"] = image_bgr.shape[:2]
        return result

    # Режим «Дефектоскопия»
    def _run_defect(self, image: np.ndarray) -> dict:
        import cv2

        class_filter = config.DEFECT_CLASSES if self.strict_defect_classes else None
        detections = self.defect_detector.detect(image, class_filter=class_filter)

        defects: list[dict] = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            poly = d.get("mask_polygon")

            # Если есть маска сегментации — считаем реальную площадь по контуру, иначе по bbox
            if poly is not None and len(poly) >= 3:
                area = int(cv2.contourArea(poly.astype(np.float32)))
            else:
                area = int((x2 - x1) * (y2 - y1))

            item = {
                "class": d["class_name"],
                "conf": round(d["conf"], 3),
                "area_px": area,
                "bbox": d["bbox"],
            }
            if poly is not None:
                item["mask_polygon"] = poly
            defects.append(item)

        total_area = sum(d["area_px"] for d in defects)
        max_single = max((d["area_px"] for d in defects), default=0)

        is_defect = (
            total_area > self.max_defect_area_px
            or max_single > self.max_single_defect_area_px
        )

        if not defects:
            reason = "Дефектов не обнаружено"
        elif is_defect:
            reason = (
                f"Найден дефект: суммарная площадь {total_area}px "
                f"(макс. единичный {max_single}px, порог {self.max_defect_area_px}px)"
            )
        else:
            reason = (
                f"Мелкие дефекты ниже порога: {total_area}px "
                f"(порог {self.max_defect_area_px}px)"
            )

        return {
            "status": "DEFECT" if is_defect else "OK",
            "defects": defects,
            "codes": [],
            "stamps": [],
            "verdict_reason": reason,
        }

    # Режим «Маркировка»
    def _run_marking(self, image: np.ndarray, ocr_scope: OcrScope = "auto") -> dict:
        codes: list[dict] = []
        stamps: list[dict] = []

        # 1. Пробуем найти регионы кодов/клейм кастомной моделью.
        #    С COCO-весами это всегда пусто (QR/DM/stamp отсутствуют в COCO).
        regions = self.marking_detector.detect(image, class_filter=config.MARKING_CLASSES)

        for r in regions:
            codes.extend(self.barcode_reader.decode_region(image, r["bbox"]))

            should_ocr = (
                ocr_scope == "regions"
                or (ocr_scope == "auto" and r["class_name"] in ("stamp", "text"))
            )
            if should_ocr:
                stamps.extend(self._ocr_region(image, r["bbox"]))

        # 2. Fallback: полный кадр. Срабатывает всегда для COCO-модели,
        #    а также когда региональное декодирование не дало результата.
        if not codes and not stamps:
            codes = self.barcode_reader.decode_full_frame(image)
            if ocr_scope in ("full", "auto"):
                stamps = self.ocr_reader.read(image)

        # Вердикт
        has_any = bool(codes or stamps)
        if self.require_marking and not has_any:
            status = "DEFECT"
            reason = "Маркировка не найдена (требуется наличие)"
        else:
            status = "OK"
            if has_any:
                reason = (
                    f"Прочитано кодов: {len(codes)}, "
                    f"текстовых строк: {len(stamps)}"
                )
            else:
                reason = "Маркировка не обнаружена"

        return {
            "status": status,
            "defects": [],
            "codes": codes,
            "stamps": stamps,
            "verdict_reason": reason,
        }

    def _ocr_region(self, image: np.ndarray, bbox: tuple) -> list[dict]:
        """OCR по региону + пересчёт bbox'ов строк в координаты кадра."""
        padding = 4
        crop = prepare_crop(image, bbox, padding=padding, use_clahe=True)
        if crop is None:
            return []

        # crop_by_bbox клиппит к границам кадра — повторяем ту же логику
        h, w = image.shape[:2]
        x1r = max(0, int(bbox[0]) - padding)
        y1r = max(0, int(bbox[1]) - padding)

        lines = self.ocr_reader.read_crop(crop)
        for ln in lines:
            bx1, by1, bx2, by2 = ln["bbox"]
            ln["bbox"] = (x1r + bx1, y1r + by1, x1r + bx2, y1r + by2)
        return lines

    # Режим «Комплексный»
        # Режим «Комплексный»
    def _run_complex(self, image: np.ndarray, ocr_scope: OcrScope = "auto") -> dict:
        defect_res = self._run_defect(image)
        marking_res = self._run_marking(image, ocr_scope=ocr_scope)

        # Собираем прямоугольники всех найденных зон маркировки (текст + коды)
        marking_boxes: list[tuple[int, int, int, int]] = []
        for s in marking_res["stamps"]:
            if s.get("bbox") and any(v > 0 for v in s["bbox"]):
                marking_boxes.append(tuple(map(int, s["bbox"])))
        for c in marking_res["codes"]:
            pos = c.get("position")
            if pos and len(pos) >= 3:
                xs = [p[0] for p in pos]
                ys = [p[1] for p in pos]
                marking_boxes.append((min(xs), min(ys), max(xs), max(ys)))

        # Отфильтровываем «дефекты», которые на самом деле являются самой маркировкой
        filtered_defects = []
        for d in defect_res["defects"]:
            dx1, dy1, dx2, dy2 = d["bbox"]
            d_area = max((dx2 - dx1) * (dy2 - dy1), 1)
            is_marking = False
            for mx1, my1, mx2, my2 in marking_boxes:
                ix1, iy1 = max(dx1, mx1), max(dy1, my1)
                ix2, iy2 = min(dx2, mx2), min(dy2, my2)
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    if inter_area / d_area > 0.35:  # пересечение > 35% площади
                        is_marking = True
                        break
            if not is_marking:
                filtered_defects.append(d)

        # Пересчитываем вердикт по очищенным дефектам
        total_area = sum(d["area_px"] for d in filtered_defects)
        max_single = max((d["area_px"] for d in filtered_defects), default=0)
        has_defect = (
            total_area > self.max_defect_area_px
            or max_single > self.max_single_defect_area_px
        )

        if not filtered_defects:
            def_reason = "Дефектов не обнаружено"
        elif has_defect:
            def_reason = (
                f"Найден дефект: суммарная площадь {total_area}px "
                f"(макс. единичный {max_single}px, порог {self.max_defect_area_px}px)"
            )
        else:
            def_reason = (
                f"Мелкие дефекты ниже порога: {total_area}px "
                f"(порог {self.max_defect_area_px}px)"
            )

        status = (
            "DEFECT"
            if has_defect or marking_res["status"] == "DEFECT"
            else "OK"
        )
        return {
            "status": status,
            "defects": filtered_defects,
            "codes": marking_res["codes"],
            "stamps": marking_res["stamps"],
            "verdict_reason": f"{def_reason} | {marking_res['verdict_reason']}",
        }

    # Утилиты
    @staticmethod
    def _empty_result(mode: str, reason: str) -> dict:
        return {
            "status": "OK",
            "mode": mode,
            "defects": [],
            "codes": [],
            "stamps": [],
            "verdict_reason": reason,
            "processing_time_ms": 0.0,
            "image_shape": (0, 0),
        }

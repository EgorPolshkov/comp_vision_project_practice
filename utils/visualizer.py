"""Отрисовка результатов pipeline поверх исходного кадра.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config


# Цвета BGR
RED = (0, 0, 220)
GREEN = (0, 180, 0)
BLUE = (200, 80, 0)
YELLOW = (0, 220, 220)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# Шрифты: ищем системный TrueType с поддержкой кириллицы (кэшируем)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}
_FONT_PATHS = [
    "C:/Windows/Fonts/arial.ttf",          # Windows
    "C:/Windows/Fonts/Arial.ttf",          # Windows (регистр)
    "C:/Windows/Fonts/segoeui.ttf",        # Windows fallback
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
    "/System/Library/Fonts/Helvetica.ttc",  # macOS
]


def _get_font(size: int) -> ImageFont.FreeTypeFont:
    """Возвращает шрифт с поддержкой кириллицы, кэшируется по размеру."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in _FONT_PATHS:
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = font
            return font
        except (OSError, IOError):
            continue
    # Fallback: PIL дефолт (кириллицы не будет, но не упадём)
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _bgr_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _text_size(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = tmp.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


# Примитивы (возвращают НОВЫЙ BGR-массив, чтобы не мутировать аргумент)
def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color_bgr: tuple,
    font_size: int = 16,
) -> np.ndarray:
    """Плашка цвета color_bgr + белый текст. Кириллица поддерживается."""
    pil = _bgr_to_pil(img)
    draw = ImageDraw.Draw(pil)
    font = _get_font(font_size)
    tw, th = _text_size(text, font)

    pad = 3
    box = (x, y - th - 2 * pad, x + tw + 2 * pad, y)
    draw.rectangle(box, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
    draw.text((x + pad, y - th - pad), text, font=font, fill=(255, 255, 255))
    return _pil_to_bgr(pil)


def _draw_polygon(img: np.ndarray, points, color, thickness: int = 2) -> None:
    if not points or len(points) < 3:
        return
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)


# Элементы результата
def draw_defects(img: np.ndarray, defects: list[dict]) -> np.ndarray:
    # 1. Сначала рисуем полупрозрачную заливку всех масок сегментации
    overlay = img.copy()
    has_masks = False
    for d in defects:
        poly = d.get("mask_polygon")
        if poly is not None and len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], RED)
            has_masks = True

    if has_masks:
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    # 2. Поверх рисуем чёткий контур полигона (или bbox, если маски нет) и подпись
    for d in defects:
        bbox = d.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        poly = d.get("mask_polygon")

        if poly is not None and len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], isClosed=True, color=RED, thickness=2)
            # Тонкая пунктирная/светлая габаритная рамка вокруг области
            cv2.rectangle(img, (x1, y1), (x2, y2), RED, 1)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2)

        label = f"{d['class']} {d['conf']:.2f} | {d['area_px']}px"
        img = _draw_label(img, label, x1, max(y1 - 4, 20), RED, font_size=14)
    return img



def draw_codes(
    img: np.ndarray,
    codes: list[dict],
    fallback_y_start: int = 60,
) -> np.ndarray:
    label_y = fallback_y_start
    for c in codes:
        label = f"{c['type']}: {c['data']}"
        pos = c.get("position")

        if pos and len(pos) >= 3:
            _draw_polygon(img, pos, GREEN, 2)
            xs = [p[0] for p in pos]
            ys = [p[1] for p in pos]
            lx, ly = min(xs), max(min(ys) - 4, 20)
            img = _draw_label(img, label, lx, ly, GREEN, font_size=14)
        else:
            img = _draw_label(img, label, 10, label_y, GREEN, font_size=16)
            label_y += 26
    return img


def draw_stamps(img: np.ndarray, stamps: list[dict]) -> np.ndarray:
    for s in stamps:
        bbox = s.get("bbox")
        label = f"{s['text']} ({s['conf']:.2f})"
        if bbox and any(v > 0 for v in bbox):
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), BLUE, 2)
            img = _draw_label(img, label, x1, max(y1 - 4, 20), BLUE, font_size=14)
    return img


def draw_verdict_banner(img: np.ndarray, status: str) -> np.ndarray:
    h, w = img.shape[:2]
    # На совсем мелких кропах (например, при тесте одного клейма) не перекрываем картинку —
    # вердикт всё равно виден в интерфейсе Streamlit под фото.
    if w < 320 or h < 240:
        return img

    is_ok = status == "OK"
    color = GREEN if is_ok else RED
    text = config.VERDICT_OK if is_ok else config.VERDICT_DEFECT

    # Масштабируем плашку пропорционально ширине кадра (от 140×38 до 240×64)
    scale = min(1.0, max(0.55, w / 1000.0))
    banner_w = int(240 * scale)
    banner_h = int(64 * scale)
    font_size = max(18, int(34 * scale))

    cv2.rectangle(img, (0, 0), (banner_w, banner_h), color, -1)

    pil = _bgr_to_pil(img)
    draw = ImageDraw.Draw(pil)
    font = _get_font(font_size)
    tw, th = _text_size(text, font)
    tx = (banner_w - tw) // 2
    ty = (banner_h - th) // 2 - int(4 * scale)
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255))
    return _pil_to_bgr(pil)



def draw_summary_overlay(img: np.ndarray, result: dict) -> np.ndarray:
    mode = result.get("mode", "?")
    time_ms = result.get("processing_time_ms", 0)
    n_d = len(result.get("defects", []))
    n_c = len(result.get("codes", []))
    n_s = len(result.get("stamps", []))

    lines = [
        f"mode: {mode}",
        f"time: {time_ms:.0f} ms",
        f"defects: {n_d}  codes: {n_c}  stamps: {n_s}",
    ]

    font_size = 14
    font = _get_font(font_size)
    pad = 8
    line_h = 20

    widths = [_text_size(t, font)[0] for t in lines]
    box_w = max(widths) + 2 * pad
    box_h = len(lines) * line_h + pad

    h, w = img.shape[:2]
    x0 = w - box_w - 10
    y0 = 10

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    pil = _bgr_to_pil(img)
    draw = ImageDraw.Draw(pil)
    for i, line in enumerate(lines):
        draw.text(
            (x0 + pad, y0 + pad + i * line_h),
            line, font=font, fill=(255, 255, 255),
        )
    return _pil_to_bgr(pil)


# Публичный API
def render_result(
    image_bgr: np.ndarray,
    result: dict,
    draw_banner: bool = True,
    draw_overlay: bool = True,
) -> np.ndarray:
    """Полная отрисовка результата pipeline. Возвращает новый кадр."""
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr

    out = image_bgr.copy()

    out = draw_defects(out, result.get("defects", []))
    out = draw_stamps(out, result.get("stamps", []))

    fallback_y = 80 if draw_banner else 20
    out = draw_codes(out, result.get("codes", []), fallback_y_start=fallback_y)

    if draw_banner:
        out = draw_verdict_banner(out, result.get("status", "OK"))
    if draw_overlay:
        out = draw_summary_overlay(out, result)

    return out

"""Streamlit UI для модуля визуального контроля качества.

Запуск: streamlit run main.py
Открыть: http://127.0.0.1:8501
"""

from __future__ import annotations

import os

os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import config
from core.barcode_reader import BarcodeReader
from core.detector import Detector
from core.ocr_reader import OCRReader
from core.pipeline import InspectionPipeline
from utils.visualizer import render_result
from datetime import datetime


# Инициализация (кэшируется на процесс)
@st.cache_resource(show_spinner=False)
def load_pipeline(
    conf_thr: float,
    max_area: int,
    max_single: int,
    strict: bool,
    ocr_lang: str,
    ocr_conf: float,
) -> InspectionPipeline:
    """Кэширует пайплайн по параметрам. Один раз на уникальную комбинацию."""
    defect_detector = Detector(config.YOLO_DEFECT_WEIGHTS, conf_threshold=conf_thr)
    marking_detector = Detector(config.YOLO_MARKING_WEIGHTS, conf_threshold=conf_thr)
    barcode_reader = BarcodeReader()
    ocr_reader = OCRReader(lang=ocr_lang, min_conf=ocr_conf)
    return InspectionPipeline(
        defect_detector=defect_detector,
        marking_detector=marking_detector,
        barcode_reader=barcode_reader,
        ocr_reader=ocr_reader,
        max_defect_area_px=max_area,
        max_single_defect_area_px=max_single,
        strict_defect_classes=strict,
    )



def to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return str(obj)


def bytes_to_bgr(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def bgr_to_jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


def save_to_logs(
    orig_bgr: np.ndarray,
    vis_bgr: np.ndarray,
    result: dict,
    source_name: str,
) -> Path:
    """Автосохранение оригинала, размеченного фото и JSON в папку logs/."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(source_name).stem
    prefix = f"{ts}_{result['status']}_{stem}"

    cv2.imwrite(str(config.LOGS_DIR / f"{prefix}_orig.jpg"), orig_bgr)
    cv2.imwrite(str(config.LOGS_DIR / f"{prefix}_vis.jpg"), vis_bgr)

    clean_result = dict(result)
    if "defects" in clean_result:
        clean_result["defects"] = [
            {k: v for k, v in d.items() if k != "mask_polygon"}
            for d in clean_result["defects"]
        ]

    json_path = config.LOGS_DIR / f"{prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(clean_result, f, default=to_jsonable, ensure_ascii=False, indent=2)

    return json_path



def make_demo_image() -> np.ndarray:
    """Синтетический QR на «металле» — для демо без фото."""
    h, w = 720, 1280
    bg = np.full((h, w, 3), 130, dtype=np.uint8)
    noise = np.random.randint(-20, 20, bg.shape[:2], dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)
    qr = cv2.QRCodeEncoder_create().encode("PART-12345-A")
    qr = cv2.resize(qr, (300, 300), interpolation=cv2.INTER_NEAREST)
    qr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    y, x = (h - 300) // 2, (w - 300) // 2
    bg[y:y + 300, x:x + 300] = qr
    return bg


# Конфиг страницы
st.set_page_config(
    page_title="Vision Inspector — MVP",
    page_icon="🔍",
    layout="wide",
)

st.title("Техническое зрение: распознавание QR, DataMatrix, клейм, буквенно-цифровых меток, составление карт глубины, сегментация, дефектоскопия. Дообучение на своих данных")
#st.caption(
#    "MVP · YOLO + zxing-cpp + PaddleOCR · "
#    "замкнутый локальный контур · без доступа в интернет"
#)

# Sidebar
with st.sidebar:
    st.header("⚙️ Параметры")

    mode = st.radio(
        "Режим работы",
        options=list(config.MODES.keys()),
        format_func=lambda k: config.MODES[k],
        index=2,
        help="defect — дефекты; marking — коды и текст; complex — оба",
    )

    _OCR_SCOPES = {
        "none": "Без OCR",
        "auto": "Авто",
        "regions": "По регионам детекции",
        "full": "Весь кадр",
    }

    ocr_scope = st.selectbox(
        "Область OCR",
        options=list(_OCR_SCOPES.keys()),
        format_func=lambda k: _OCR_SCOPES[k],
        index=1,
        help=(
            "Без OCR — без OCR (быстро); Авто — по регионам + fallback; "
            "По регионам детекции — только по регионам YOLO; Весь кадр — обработка всего кадра (медленнее)"
        ),
    )


    st.divider()
    st.subheader("Пороги дефектов")
    max_area = st.slider(
        "Макс. суммарная площадь, px", 100, 50000, 5000, step=100,
    )
    max_single = st.slider(
        "Макс. единичный дефект, px", 100, 20000, 3000, step=100,
    )
    strict = st.checkbox(
        "Строгие классы дефектов",
        value=True,
        help=(
            "True — считать дефектами только классы из DEFECT_CLASSES. "
            "False — любая детекция YOLO (для демо на COCO)."
        ),
    )

    st.divider()
    st.subheader("Детектор / OCR")
    conf_thr = st.slider(
        "YOLO conf threshold", 0.05, 0.95, 0.15, step=0.05,
        help="Изменение триггерит перезагрузку модели (2–3 сек)",
    )
    ocr_lang = st.selectbox("Язык OCR", ["en", "ru"], index=0)
    ocr_conf = st.slider("OCR min conf", 0.1, 0.95, 0.5, step=0.05)

    st.divider()
    st.caption("© Командная работа · 2026")

# Источник изображения
src = st.radio(
    "Источник",
    ["Загрузить файл", "Демо-сцена (QR на металле)"],
    horizontal=True,
)

image = None
image_name = "demo.jpg"

if src == "Загрузить файл":
    uploaded = st.file_uploader(
        "Изображение детали",
        type=["jpg", "jpeg", "png", "bmp"],
    )
    if uploaded is None:
        st.info("👆 Загрузите фото, либо переключитесь на демо-сцену.")
        st.stop()
    image = bytes_to_bgr(uploaded.read())
    image_name = uploaded.name
else:
    image = make_demo_image()
    st.info("Используется синтетическая сцена: QR-код на шумном сером фоне.")

if image is None:
    st.error("Не удалось прочитать изображение.")
    st.stop()

# Инициализация пайплайна
with st.spinner("Инициализация моделей (первый запуск — до 60 сек)..."):
    pipeline = load_pipeline(
        conf_thr=conf_thr,
        max_area=max_area,
        max_single=max_single,
        strict=strict,
        ocr_lang=ocr_lang,
        ocr_conf=ocr_conf,
    )

# Обработка
with st.spinner("Обработка..."):
    result = pipeline.process_image(image, mode=mode, ocr_scope=ocr_scope)
    vis = render_result(image, result)

    # Сохраняем в logs/ только при новом фото или смене параметров (без дублей при клике на кнопки)
    run_key = (image_name, image.shape, mode, ocr_scope, conf_thr, max_area, max_single, strict, ocr_conf)
    if st.session_state.get("last_logged_key") != run_key:
        save_to_logs(image, vis, result, image_name)
        st.session_state["last_logged_key"] = run_key

# Отображение
col1, col2 = st.columns(2)
with col1:
    st.subheader("Исходное изображение")
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
with col2:
    st.subheader("Обработанное изображение")
    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)

# Вердикт
if result["status"] == "OK":
    st.success(f"✅ {config.VERDICT_OK} — {result['verdict_reason']}")
else:
    st.error(f"❌ {config.VERDICT_DEFECT} — {result['verdict_reason']}")

# Метрики
m1, m2, m3, m4 = st.columns(4)
m1.metric("Дефекты", len(result["defects"]))
m2.metric("Коды", len(result["codes"]))
m3.metric("Клейма", len(result["stamps"]))
m4.metric("Время", f"{result['processing_time_ms']:.0f} мс")

# Детали
with st.expander("JSON-ответ", expanded=False):
    st.json(result)

with st.expander(f"🔴 Дефекты ({len(result['defects'])})", expanded=False):
    if result["defects"]:
        clean_defects_table = [
            {k: v for k, v in d.items() if k != "mask_polygon"}
            for d in result["defects"]
        ]
        st.dataframe(clean_defects_table, width="stretch")
    else:
        st.info("Дефекты не обнаружены")

with st.expander(f"🟢 Коды ({len(result['codes'])})", expanded=False):
    if result["codes"]:
        st.dataframe(result["codes"], use_container_width=True)
    else:
        st.info("Коды не найдены")

with st.expander(f"🔵 Клейма и текст ({len(result['stamps'])})", expanded=False):
    if result["stamps"]:
        st.dataframe(result["stamps"], use_container_width=True)
    else:
        st.info("Текст не распознан")

# Скачивание
st.divider()
d1, d2 = st.columns(2)
d1.download_button(
    "💾 Скачать обработанное изображение",
    data=bgr_to_jpeg(vis),
    file_name=f"processed_{Path(image_name).stem}.jpg",
    mime="image/jpeg",
    use_container_width=True,
)
d2.download_button(
    "📄 Скачать JSON",
    data=json.dumps(result, default=to_jsonable, ensure_ascii=False, indent=2),
    file_name=f"result_{Path(image_name).stem}.json",
    mime="application/json",
    use_container_width=True,
)

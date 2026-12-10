from pathlib import Path

# Пути
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
TEST_DATA_DIR = BASE_DIR / "test_data"

# Модели
YOLO_MARKING_WEIGHTS = MODELS_DIR / "best.pt"
YOLO_DEFECT_WEIGHTS = MODELS_DIR / "metal-surface-defect-yolo11s-seg.pt"

# Пороги
DEFECT_CONF_THRESHOLD = 0.25
CODE_CONF_THRESHOLD = 0.5
OCR_CONF_THRESHOLD = 0.5

# Пороги вердикта
MAX_DEFECT_AREA_PX = 5000         # суммарная площадь всех дефектов
MAX_SINGLE_DEFECT_AREA_PX = 3000  # площадь одного дефекта
REQUIRE_MARKING_PRESENCE = False  # требовать наличие маркировки в marking-режиме

# Классы (заглушка, реальные придут из дообученной модели)
DEFECT_CLASSES = ["Dark Spot", "Fold", "Oxidation", "Porosity", "Scratch", "Stain"]
MARKING_CLASSES = ["qr", "datamatrix", "stamp", "text"]

# Режимы работы
MODES = {
    "defect":  "Дефектоскопия и сегментация",
    "marking": "Маркировка",
    "complex": "Комплексный контроль",
}

# Вердикты
VERDICT_OK = "ГОДЕН"
VERDICT_DEFECT = "БРАК"
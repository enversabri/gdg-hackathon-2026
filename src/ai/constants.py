# Sabit veriler
from pathlib import Path

CAT_COLS = ["durak_id", "hat_id", "yon", "universite_durumu"]
NUM_COLS = ["saat", "haftanin_gunu", "ay", "resmi_tatil", "sicaklik_c", "yagis_orani"]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "yolcu_sayisi"

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_demand.json"
META_PATH = MODEL_DIR / "metadata.json"
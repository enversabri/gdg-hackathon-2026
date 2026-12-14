"""Ayarlar. Hepsi ortam değişkeniyle ezilebilir."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ROTA_DATA_DIR", BASE / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "rota.db"
WEB_DIR = BASE / "ui"

LINES = ("14A", "14B")
STOP_COUNT = 20
HOURS = range(7, 23)  # 07:00-22:00

CAPACITY = {"Standart": 90, "Midibüs": 45}
COMFORT_LIMIT = 58
MIDI_LIMIT = 32

ROUTE_KM = float(os.getenv("ROTA_ROUTE_KM", "18"))
FUEL_L_100KM = {
    "Standart": float(os.getenv("ROTA_FUEL_STD", "38")),
    "Midibüs": float(os.getenv("ROTA_FUEL_MIDI", "24")),
}

PRIOR_WEIGHT = float(os.getenv("ROTA_PRIOR_WEIGHT", "20"))
TOKEN_TTL = int(os.getenv("ROTA_TOKEN_TTL_HOURS", "12")) * 3600
CORS_ORIGINS = [o.strip() for o in os.getenv("ROTA_CORS_ORIGINS", "*").split(",") if o.strip()]
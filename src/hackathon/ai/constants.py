from pathlib import Path

# ==============================================================================
# VERİ ŞEMASI SABİTLERİ
# ==============================================================================
CAT_COLS = ["durak_id", "hat_id", "yon", "universite_durumu"]
NUM_COLS = ["saat", "haftanin_gunu", "ay", "resmi_tatil", "sicaklik_c", "yagis_orani"]

FEATURES = CAT_COLS + NUM_COLS
TARGET = "yolcu_sayisi"

# ==============================================================================
# MODEL, HAFIZA TAMPONU (REPLAY BUFFER) VE LOG YOLLARI
# ==============================================================================
MODEL_DIR = Path("models")
VERSIONS_DIR = MODEL_DIR / "versions"
MODEL_PATH = MODEL_DIR / "xgb_demand.json"
META_PATH = MODEL_DIR / "metadata.json"
REPLAY_BUFFER_PATH = MODEL_DIR / "replay_buffer.csv"
LEARNING_LOG_PATH = MODEL_DIR / "learning_log.json"

DEFAULT_CSV_PATH = Path("data/erzincan_14ab_veri.csv")
STOPS_CSV_PATH = Path("data/duraklar_14ab.csv")

# ==============================================================================
# SÜREKLİ ÖĞRENME (CONTINUAL LEARNING) HİPERPARAMETRELERİ
# ==============================================================================
DRIFT_MAE_THRESHOLD = 3.5       # Bu hata eşiği aşılırsa "Kavram Kayması (Drift)" alarmı tetiklenir
REPLAY_BUFFER_MAX_ROWS = 6000   # Geçmişi unutmamak için saklanan deneyim havuzu boyutu
INCREMENTAL_TREES = 80          # Her yeni öğrenme turunda mevcut beynin üzerine eklenecek ağaç sayısı
INCREMENTAL_LR = 0.08           # Yeni duruma hızlı uyum sağlamak için artımlı öğrenme hızı
NEW_DATA_SAMPLE_WEIGHT = 5.0    # Yeni gelen gerçek veriye verilen öncelik katsayısı

# ==============================================================================
# İNSAN OKUNABİLİR ÖZELLİK ETİKETLERİ
# ==============================================================================
FEATURE_LABELS: dict[str, str] = {
    "durak_id": "Durak Konumu",
    "hat_id": "Otobüs Hattı",
    "yon": "Sefer Yönü",
    "universite_durumu": "Üniversite Takvimi",
    "saat": "Saat Dilimi",
    "haftanin_gunu": "Haftanın Günü",
    "ay": "Ay / Mevsim",
    "resmi_tatil": "Resmi Tatil",
    "sicaklik_c": "Hava Sıcaklığı",
    "yagis_orani": "Yağış Oranı",
}

GUN_ADLARI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AY_ADLARI = {
    1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan",
    5: "Mayıs", 6: "Haziran", 7: "Temmuz", 8: "Ağustos",
    9: "Eylül", 10: "Ekim", 11: "Kasım", 12: "Aralık",
}
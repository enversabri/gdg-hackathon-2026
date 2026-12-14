"""
API çalışma zamanı ayarları.

Tüm değerler ortam değişkenlerinden okunur; ek bağımlılık (pydantic-settings)
gerektirmez. Örnek:

    export HACKATHON_ADMIN_API_KEY="gizli-anahtar"
    export HACKATHON_CORS_ORIGINS="http://localhost:5500,http://127.0.0.1:5500"
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_title: str = "Erzincan 14-A / 14-B Akıllı Ulaşım API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"

    # Boş bırakılırsa yönetim (model eğitimi, öğrenme, sıfırlama) uçları korumasız çalışır.
    admin_api_key: str | None = field(
        default_factory=lambda: os.getenv("HACKATHON_ADMIN_API_KEY") or None
    )
    # Yönetici paneli girişi (login.html). Şifre tanımlı değilse ve API anahtarı da
    # yoksa sistem "geliştirme modunda" çalışır: giriş her bilgiyle kabul edilir.
    admin_username: str = field(
        default_factory=lambda: os.getenv("HACKATHON_ADMIN_USER", "admin")
    )
    admin_password: str | None = field(
        default_factory=lambda: os.getenv("HACKATHON_ADMIN_PASSWORD") or None
    )
    token_ttl_minutes: int = int(os.getenv("HACKATHON_TOKEN_TTL_MIN", "480"))

    cors_origins: list[str] = field(
        default_factory=lambda: _split_csv(os.getenv("HACKATHON_CORS_ORIGINS", "*"))
    )

    # Tek istekte kabul edilen en fazla kayıt (toplu tahmin / gözlem gönderimi)
    max_batch_records: int = int(os.getenv("HACKATHON_MAX_BATCH", "5000"))
    # Global SHAP önem analizinde varsayılan örneklem boyutu
    default_global_shap_sample: int = int(os.getenv("HACKATHON_SHAP_SAMPLE", "500"))

    # SQLite veritabanı (araç kayıtları + saha gözlemleri)
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("HACKATHON_DB_PATH", "data/rota.db"))
    )
    # Akademik takvim: baslangic,bitis,durum (normal|sinav|tatil)
    academic_calendar_path: Path = field(
        default_factory=lambda: Path(os.getenv("HACKATHON_TAKVIM", "data/akademik_takvim.csv"))
    )
    # Konum paylaşılmazsa kullanılacak nokta (Erzincan merkez)
    default_lat: float = float(os.getenv("HACKATHON_DEFAULT_LAT", "39.7500"))
    default_lon: float = float(os.getenv("HACKATHON_DEFAULT_LON", "39.4917"))
    # Hava durumu / resmi tatil için dış servis çağrıları (Open-Meteo, Nager.Date)
    external_lookups: bool = os.getenv("HACKATHON_EXTERNAL_LOOKUPS", "1") == "1"

    # Arayüz (index.html, admin.html) aynı sunucudan /ui altında servis edilir
    ui_dir: Path = Path(__file__).resolve().parent.parent / "ui"
    serve_ui: bool = os.getenv("HACKATHON_SERVE_UI", "1") == "1"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.admin_api_key or self.admin_password)


settings = Settings()
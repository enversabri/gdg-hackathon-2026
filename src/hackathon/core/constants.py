# ==============================================================================
# ERZİNCAN HAT VE ARAÇ FİLOSU SABİTLERİ
# ==============================================================================
from typing import Any


ROUTE_CONFIGS: dict[str, dict[str, Any]] = {
    "14B": {
        "name": "14-B (Yalnızbağ Yerleşkesi - Ana Cadde - Merkez)",
        "stops_from_campus": [
            "D01", "D02", "D03", "D04", "D05", "D06", "D07", "D09", "D10", "D11", "D12"
        ],
        "headway_weekday_min": 8,   # Hafta içi 8 dk aralık (saatte ~7.5 -> 8 sefer)
        "headway_weekend_min": 15,  # Hafta sonu 15 dk aralık (saatte 4 sefer)
        "route_length_km": 16.5,    # Tek yön hat uzunluğu (km)
    },
    "14A": {
        "name": "14-A (Yalnızbağ Yerleşkesi - Dörtyol - Güney Mahalleleri)",
        "stops_from_campus": [
            "D01", "D02", "D13", "D14", "D07", "D08", "D15", "D16", "D17", "D18", "D19", "D20"
        ],
        "headway_weekday_min": 15,  # Hafta içi 15 dk aralık (saatte 4 sefer)
        "headway_weekend_min": 20,  # Hafta sonu 20 dk aralık (saatte 3 sefer)
        "route_length_km": 18.0,    # Tek yön hat uzunluğu (km)
    },
}

BUS_SPECS: dict[str, dict[str, Any]] = {
    "midibus": {
        "label": "Midibüs (45 Kişilik)",
        "capacity": 45,
        "seated": 20,               # Oturma yeri (varsayım: filonuza göre güncelleyin)
        "comfortable_limit": 30,    # Saat içi yığılma dahil güvenli eşik
        "fuel_l_per_100km": 24.0,   # Şehir içi ortalama yakıt tüketimi
    },
    "standard": {
        "label": "Standart Otobüs (90 Kişilik)",
        "capacity": 90,
        "seated": 32,               # Oturma yeri (varsayım: 12m solo şehir otobüsü)
        "comfortable_limit": 58,    # Pik seferde durakta yolcu bırakmama eşiği
        "fuel_l_per_100km": 38.0,   # 12m solo belediye otobüsü tüketimi
    },
}

DIESEL_PRICE_TL = 44.50          # Güncel motorin litre fiyatı (TL)
PEAK_WAVE_CONCENTRATION = 2.35   # Ders/mesai zili öncesi tek seferdeki yolcu yoğunlaşma katsayısı
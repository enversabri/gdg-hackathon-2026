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
        "fleet_size": 16,           # Belediye 14-B hat haritası: 16 araç
    },
    "14A": {
        "name": "14-A (Yalnızbağ Yerleşkesi - Dörtyol - Güney Mahalleleri)",
        "stops_from_campus": [
            "D01", "D02", "D13", "D14", "D07", "D08", "D15", "D16", "D17", "D18", "D19", "D20"
        ],
        "headway_weekday_min": 15,  # Hafta içi 15 dk aralık (saatte 4 sefer)
        "headway_weekend_min": 20,  # Hafta sonu 20 dk aralık (saatte 3 sefer)
        "route_length_km": 18.0,    # Tek yön hat uzunluğu (km)
        "fleet_size": 12,           # VARSAYIM: yayımlanmış veri yok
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
PEAK_WAVE_CONCENTRATION = 2.35   # (Kullanılmıyor) Eski sabit yoğunlaşma katsayısı; yerini saat içi geliş eğrisi aldı

# Tur süresi: bir aracın gidiş + dönüş yapıp tekrar kalkışa hazır olması
AVG_SPEED_KMH = 18.0             # Şehir içi ortalama ticari hız (duraklar dahil)
LAYOVER_MIN = 10                 # Hat sonlarında toplam bekleme / dinlenme

# Ek sefer yalnızca yolcu durakta kalıyorsa veya konfor sınırı bu kadar aşılıyorsa önerilir
EXTRA_TRIP_MIN_EXCESS = 10
# ==============================================================================
# DURAK KONUMLARI (TEMSİLİ)
# ==============================================================================
# Gerçek durak koordinatları elimizde olmadığı için harita gösterimi amacıyla
# YAKLAŞIK konumlar kullanılır. Kampüs (Erzincan-Sivas yolu 12. km) ve Dörtyol
# (şehir merkezi) referans alınmış, diğer duraklar hat sırasına göre aralarına
# yerleştirilmiştir. duraklar_14ab.csv dosyasına "enlem" ve "boylam" sütunları
# eklenirse bu değerlerin yerine onlar kullanılır.
STOP_COORDS_APPROX: dict[str, tuple[float, float]] = {
    "D01": (39.7180, 39.3580),  # Yalnızbağ Yerleşkesi (EBYÜ)
    "D02": (39.7215, 39.3800),
    "D03": (39.7262, 39.4000),
    "D04": (39.7310, 39.4180),
    "D05": (39.7350, 39.4350),
    "D06": (39.7395, 39.4520),
    "D07": (39.7430, 39.4740),
    "D08": (39.7467, 39.4914),  # Dörtyol (Merkez)
    "D09": (39.7525, 39.4860),
    "D10": (39.7560, 39.4980),
    "D11": (39.7600, 39.5100),
    "D12": (39.7650, 39.5230),
    "D13": (39.7200, 39.3950),
    "D14": (39.7290, 39.4250),
    "D15": (39.7400, 39.4990),
    "D16": (39.7350, 39.5050),
    "D17": (39.7300, 39.5000),
    "D18": (39.7250, 39.5080),
    "D19": (39.7200, 39.5020),
    "D20": (39.7150, 39.5100),
}

# Kapalı (kabinli) duraklar — TEMSİLİ. duraklar_14ab.csv dosyasına "kapali_durak"
# sütunu (true/false) eklenirse bu liste yerine o kullanılır.
SHELTERED_STOPS_APPROX: set[str] = {"D01", "D07", "D08", "D10", "D13", "D17"}

# Yaya yürüme hızı (metre/dakika) ve sokak ağı dolanma katsayısı (kuş uçuşu -> yürüme)
WALK_M_PER_MIN = 80
WALK_DETOUR_FACTOR = 1.3
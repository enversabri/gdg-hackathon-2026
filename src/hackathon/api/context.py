"""
Yolcu bağlamı: konumdan ve takvimden tahmin formunu otomatik doldurur.

- En yakın durak  : duraklar CSV'sindeki koordinatlardan (haversine)
- Hava durumu     : Open-Meteo (API anahtarı gerekmez), 15 dk önbellek
- Resmi tatil     : Nager.Date (TR), ulaşılamazsa sabit tarihli tatiller
- Üniversite      : data/akademik_takvim.csv (baslangic,bitis,durum), yoksa varsayılan kural
- Saat / gün / ay : Europe/Istanbul saatine göre
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from hackathon.ai.constants import STOPS_CSV_PATH
from hackathon.core.constants import ROUTE_CONFIGS

TZ = ZoneInfo("Europe/Istanbul")
CAMPUS_STOP = "D01"  # Her iki hattın kampüs (Yalnızbağ) durağı

LAT_COLS = ("enlem", "lat", "latitude")
LON_COLS = ("boylam", "lon", "lng", "longitude")

# Dini bayramlar her yıl değiştiği için bu liste yalnızca sabit tarihli tatilleri içerir.
FIXED_HOLIDAYS = {(1, 1), (4, 23), (5, 1), (5, 19), (7, 15), (8, 30), (10, 29)}

_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _cached(key: str, ttl: float, loader):
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > time.time():
            return hit[1]
    value = loader()
    with _cache_lock:
        _cache[key] = (time.time() + ttl, value)
    return value


def fetch_json(url: str, timeout: float = 4.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "erzincan-akilli-ulasim/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (sabit https adresleri)
        return json.loads(resp.read().decode("utf-8"))


# ------------------------------------------------------------------------------
# DURAKLAR
# ------------------------------------------------------------------------------
def load_stops(path: Path = STOPS_CSV_PATH) -> list[dict[str, Any]]:
    """Durakları (varsa koordinatlarıyla) ve geçtiği hatlarla döndürür."""
    if not path.exists():
        return []
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    lat_col = next((cols[c] for c in LAT_COLS if c in cols), None)
    lon_col = next((cols[c] for c in LON_COLS if c in cols), None)
    name_col = cols.get("ad") or cols.get("durak_adi") or cols.get("name")

    stops = []
    for _, row in df.iterrows():
        sid = str(row[cols["durak_id"]])
        item: dict[str, Any] = {
            "durak_id": sid,
            "ad": str(row[name_col]) if name_col else sid,
            "hatlar": [h for h, cfg in ROUTE_CONFIGS.items() if sid in cfg["stops_from_campus"]],
            "lat": None,
            "lon": None,
        }
        if lat_col and lon_col and pd.notna(row[lat_col]) and pd.notna(row[lon_col]):
            item["lat"], item["lon"] = float(row[lat_col]), float(row[lon_col])
        stops.append(item)
    return stops


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_stop(lat: float, lon: float, stops: list[dict[str, Any]]) -> dict[str, Any] | None:
    located = [s for s in stops if s["lat"] is not None and s["hatlar"]]
    if not located:
        return None
    best = min(located, key=lambda s: haversine_m(lat, lon, s["lat"], s["lon"]))
    return {**best, "mesafe_m": round(haversine_m(lat, lon, best["lat"], best["lon"]))}


# ------------------------------------------------------------------------------
# HAVA DURUMU (Open-Meteo saatlik tahmin, 7 gün)
# ------------------------------------------------------------------------------
# Model, eğitim verisinde "yagis_orani" alanını yağış ŞİDDETİ olarak öğrendi:
# yağmıyorsa 0, yağıyorsa 0.05-1.0. Bu nedenle yağış ihtimali değil, tahmin edilen
# saatlik yağış miktarı (mm) şiddete çevrilir. ~2.5 mm/saat ve üzeri = kuvvetli (1.0).
HEAVY_RAIN_MM_PER_HOUR = 2.5
MAX_DISTANCE_FROM_CITY_KM = 50


def rain_intensity(mm: float) -> float:
    if mm is None or mm <= 0:
        return 0.0
    return round(min(1.0, max(0.05, mm / HEAVY_RAIN_MM_PER_HOUR)), 2)


def get_forecast(lat: float, lon: float, now: dt.datetime) -> dict[tuple[str, int], dict[str, Any]] | None:
    """{(YYYY-AA-GG, saat): {sicaklik_c, yagis_orani, yagis_mm, yagis_ihtimali}}"""
    key = f"fc:{lat:.2f}:{lon:.2f}:{now:%Y%m%d%H}"

    def load():
        params = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.4f}",
                "longitude": f"{lon:.4f}",
                "hourly": "temperature_2m,precipitation,precipitation_probability",
                "timezone": "Europe/Istanbul",
                "forecast_days": 7,
            }
        )
        data = fetch_json(f"https://api.open-meteo.com/v1/forecast?{params}")
        h = data["hourly"]
        out = {}
        for i, stamp in enumerate(h["time"]):
            day, hour = stamp[:10], int(stamp[11:13])
            mm = h.get("precipitation", [None] * len(h["time"]))[i]
            prob = h.get("precipitation_probability", [None] * len(h["time"]))[i]
            temp = h["temperature_2m"][i]
            if temp is None:
                continue
            out[(day, hour)] = {
                "sicaklik_c": round(float(temp), 1),
                "yagis_mm": round(float(mm or 0.0), 1),
                "yagis_orani": rain_intensity(float(mm or 0.0)),
                "yagis_ihtimali": None if prob is None else int(prob),
            }
        return out

    try:
        return _cached(key, 1800, load)
    except Exception:
        return None


# ------------------------------------------------------------------------------
# RESMİ TATİL & AKADEMİK TAKVİM
# ------------------------------------------------------------------------------
def is_public_holiday(day: dt.date) -> tuple[bool, str]:
    def load():
        data = fetch_json(f"https://date.nager.at/api/v3/PublicHolidays/{day.year}/TR")
        return {item["date"] for item in data}

    try:
        dates = _cached(f"hol:{day.year}", 86_400, load)
        return day.isoformat() in dates, "Nager.Date"
    except Exception:
        return (day.month, day.day) in FIXED_HOLIDAYS, "sabit tarihli tatiller (dini bayramlar hariç)"


def university_status(day: dt.date, calendar_path: Path) -> tuple[str, str]:
    if calendar_path.exists():
        with calendar_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    start = dt.date.fromisoformat(row["baslangic"].strip())
                    end = dt.date.fromisoformat(row["bitis"].strip())
                except (KeyError, ValueError):
                    continue
                durum = row.get("durum", "").strip()
                if start <= day <= end and durum in {"normal", "sinav", "tatil"}:
                    return durum, calendar_path.name
        return "normal", calendar_path.name
    # Takvim dosyası yoksa: yaz dönemi tatil, diğer günler normal eğitim
    if day.month in (7, 8) or (day.month == 9 and day.day < 15):
        return "tatil", "varsayılan kural (akademik takvim dosyası yok)"
    return "normal", "varsayılan kural (akademik takvim dosyası yok)"


# ------------------------------------------------------------------------------
# BİRLEŞİK BAĞLAM
# ------------------------------------------------------------------------------
def build_context(
    lat: float | None,
    lon: float | None,
    default_location: tuple[float, float],
    calendar_path: Path,
    external: bool = True,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    now = now or dt.datetime.now(TZ)
    notes: list[str] = []
    from_device = lat is not None and lon is not None
    if not from_device:
        lat, lon = default_location
        notes.append("Konum paylaşılmadı; Erzincan merkezi kullanıldı.")

    saat = now.hour
    if saat < 7:
        saat = 7
        notes.append("Sefer saatleri 07:00'de başlıyor; ilk sefer gösteriliyor.")
    elif saat > 22:
        saat = 22
        notes.append("Son sefer saati 22:00; son sefer gösteriliyor.")

    stops = load_stops()
    near = nearest_stop(lat, lon, stops) if from_device else None
    if near and near["mesafe_m"] > 5000:
        notes.append(f"En yakın durak {near['mesafe_m'] / 1000:.1f} km uzakta; hat dışında olabilirsiniz.")

    if near:
        hat_id = near["hatlar"][0]
        durak_id = near["durak_id"]
        # Kampüs durağından yalnızca merkeze dönüş yapılır; diğer duraklarda sabah kampüse, öğleden sonra merkeze
        yon = "donus" if durak_id == CAMPUS_STOP else ("gidis" if saat < 13 else "donus")
    else:
        hat_id, durak_id, yon = None, None, ("gidis" if saat < 13 else "donus")

    # Hat Erzincan'da: konum şehirden uzaksa hava durumu Erzincan için alınır
    wx_lat, wx_lon, wx_src = lat, lon, ("cihaz" if from_device else "varsayilan")
    if from_device and haversine_m(lat, lon, *default_location) > MAX_DISTANCE_FROM_CITY_KM * 1000:
        wx_lat, wx_lon, wx_src = default_location[0], default_location[1], "varsayilan"
        notes.append("Konumunuz Erzincan dışında; hava durumu Erzincan için alındı.")

    forecast = get_forecast(wx_lat, wx_lon, now) if external else None
    weather = forecast.get((now.date().isoformat(), saat)) if forecast else None
    if weather is None:
        notes.append("Hava durumu alınamadı; sıcaklık ve yağış elle girilmeli.")
    hourly_forecast = [
        {"tarih": d, "haftanin_gunu": dt.date.fromisoformat(d).weekday(), "saat": h, **v}
        for (d, h), v in sorted((forecast or {}).items())
        if 7 <= h <= 22 and d >= now.date().isoformat()  # bugünün geçmiş saatleri dahil
    ]
    holiday, holiday_src = is_public_holiday(now.date()) if external else (
        (now.month, now.day) in FIXED_HOLIDAYS, "sabit tarihli tatiller (dini bayramlar hariç)"
    )
    uni, uni_src = university_status(now.date(), calendar_path)

    return {
        "zaman": now.isoformat(timespec="minutes"),
        "konum": {"lat": lat, "lon": lon, "kaynak": "cihaz" if from_device else "varsayilan"},
        "en_yakin_durak": (
            {k: near[k] for k in ("durak_id", "ad", "hatlar", "mesafe_m", "lat", "lon")} if near else None
        ),
        "oneri": {
            "hat_id": hat_id,
            "durak_id": durak_id,
            "yon": yon,
            "saat": saat,
            "haftanin_gunu": now.weekday(),
            "ay": now.month,
            "resmi_tatil": int(holiday),
            "universite_durumu": uni,
            "sicaklik_c": weather["sicaklik_c"] if weather else None,
            "yagis_orani": weather["yagis_orani"] if weather else None,
            "yagis_ihtimali": weather["yagis_ihtimali"] if weather else None,
        },
        "hava_tahmini": hourly_forecast,
        "hava_konumu": {"lat": wx_lat, "lon": wx_lon, "kaynak": wx_src},
        "kaynaklar": {
            "hava": "Open-Meteo" if weather else None,
            "resmi_tatil": holiday_src,
            "universite_durumu": uni_src,
        },
        "notlar": notes,
    }

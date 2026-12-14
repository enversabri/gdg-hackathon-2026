"""Yoğunluk tahmini ve sefer planı.

Tahmin iki katmanlıdır:
  1. Öncül (prior): saat, hava, takvim ve hat için kural tabanlı katsayılar. Gözlem yokken kullanılır.
  2. Gözlem: `observations` tablosundaki gerçek yolcu sayıları. Aynı hat/yön/saat/takvim kovasındaki
     durak ortalaması, n/(n+PRIOR_WEIGHT) ağırlığıyla öncülün yerini alır.
Yeterli veri biriktiğinde bu dosyadaki `blend` yerine bir ML modeli (ör. gradient boosting) konabilir.
"""
import math
import sqlite3
from dataclasses import dataclass

from . import config as C

SHAPE = [.22, .31, .4, .48, .57, .64, .71, .78, .85, .91, .95, 1, .97, .9, .82, .7, .56, .42, .25, .08]
CALENDAR = {"normal": 0, "exam": 12, "holiday": -20}
FIXED_MINUTES = [0, 15, 30, 45]


@dataclass
class Ctx:
    line: str
    direction: str  # go | back
    hour: int
    temperature: float
    rain: float
    calendar: str
    holiday: int = 0
    dow: int | None = None  # 0 = pazartesi


def drivers(c: Ctx) -> list[tuple[str, float]]:
    """Tepe yüke katkı (yolcu). TreeSHAP yerine şeffaf, toplanabilir katkılar."""
    rush = math.exp(-((c.hour - (8 if c.direction == "go" else 17)) ** 2) / 5)
    d = [
        (f"Saat {c.hour:02d}:00", rush * 24 - 6),
        (f"{c.temperature:g}°C Erzincan havası", max(0, 10 - c.temperature) * .26),
        (f"Yağış %{c.rain:g}", c.rain * .08),
        ("Üniversite takvimi", CALENDAR[c.calendar]),
        (f"Hat {c.line}", 3 if c.line == "14A" else -4),
    ]
    if c.holiday:
        d.append(("Resmi tatil", -15))
    if c.dow is not None and c.dow >= 5:
        d.append(("Hafta sonu", -10))
    return d


def prior_loads(c: Ctx) -> tuple[list[float], list[tuple[str, float]]]:
    d = drivers(c)
    peak = max(8, 48 + sum(v for _, v in d))
    shape = SHAPE if c.direction == "go" else SHAPE[::-1]
    return [k * peak for k in shape], d


def observed(db: sqlite3.Connection, c: Ctx) -> dict[str, tuple[float, int]]:
    rows = db.execute(
        """SELECT stop_id, AVG(passengers) a, COUNT(*) n FROM observations
           WHERE line=? AND direction=? AND hour=? AND calendar=? AND holiday=? GROUP BY stop_id""",
        (c.line, c.direction, c.hour, c.calendar, c.holiday),
    ).fetchall()
    return {r["stop_id"]: (r["a"], r["n"]) for r in rows}


def blend(db: sqlite3.Connection, c: Ctx):
    """-> (yükler[20], katkılar, kullanılan gözlem sayısı)"""
    prior, d = prior_loads(c)
    obs = observed(db, c)
    loads, used = [], 0
    for i, p in enumerate(prior):
        a, n = obs.get(f"D{i + 1:02d}", (0.0, 0))
        used += n
        loads.append(round((n * a + C.PRIOR_WEIGHT * p) / (n + C.PRIOR_WEIGHT)))
    return loads, d, used


def departures(hour: int, peak: int) -> tuple[list[str], list[str], int]:
    extra = 2 if peak > 75 else 1 if peak > C.COMFORT_LIMIT else 0
    n = len(FIXED_MINUTES) + extra
    mins = FIXED_MINUTES if not extra else [round(60 * i / n) for i in range(n)]
    hm = lambda m: f"{hour:02d}:{m:02d}"
    return [hm(m) for m in FIXED_MINUTES], [hm(m) for m in mins], extra


def optimize_hour(db: sqlite3.Connection, c: Ctx) -> dict:
    loads, d, used = blend(db, c)
    peak = max(loads)
    fixed, dynamic, _ = departures(c.hour, peak)
    return {
        "loads": loads,
        "shap": [[k, round(v, 2)] for k, v in d],
        "fixed_departures": fixed,
        "dynamic_departures": dynamic,
        "bottleneck_stop_name": _stop_name(db, loads.index(peak) + 1),
        "data_points": used,
        "source": "model" if used else "prior",
    }


def simulate_day(db: sqlite3.Connection, c: Ctx) -> dict:
    std, midi = C.FUEL_L_100KM["Standart"], C.FUEL_L_100KM["Midibüs"]
    fuel = stranded = 0.0
    hourly = []
    for h in C.HOURS:
        loads, _, _ = blend(db, Ctx(**{**c.__dict__, "hour": h}))
        peak = max(loads)
        _, _, extra = departures(h, peak)
        use_midi = peak < C.MIDI_LIMIT
        if use_midi:
            fuel += len(FIXED_MINUTES) * C.ROUTE_KM * (std - midi) / 100
        fuel -= extra * C.ROUTE_KM * std / 100
        if extra:
            stranded += (peak - C.COMFORT_LIMIT) * len(FIXED_MINUTES)
        hourly.append({"hour": h, "peak": peak, "stop": _stop_name(db, loads.index(peak) + 1),
                       "extra_trips": extra, "vehicle": "Midibüs" if use_midi else "Standart"})
    return {"prevented_stranded": round(max(0, stranded)), "daily_fuel_l": round(fuel, 1), "hourly": hourly}


def _stop_name(db: sqlite3.Connection, seq: int) -> str:
    r = db.execute("SELECT name FROM stops WHERE seq=?", (seq,)).fetchone()
    return r["name"] if r else f"D{seq:02d}"

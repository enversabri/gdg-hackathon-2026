import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

from hackathon.ai.constants import DEFAULT_CSV_PATH, META_PATH, MODEL_PATH, STOPS_CSV_PATH
from hackathon.ai.explainer import DemandExplainer
from hackathon.ai.predict import Predictor
from hackathon.ai.train import train_model
from hackathon.core.constants import BUS_SPECS, ROUTE_CONFIGS
from hackathon.core.optimizer import FleetOptimizer
from hackathon.core.scheduler import DynamicHeadwayScheduler

from . import config as C
from . import model as M
from .db import connect, get_db, init_db
from .security import check_password, hash_password, make_token, require_admin

Line = Literal["14A", "14B"]
Status = Literal["Seferde", "Beklemede", "Bakımda"]
VType = Literal["Standart", "Midibüs"]

if not MODEL_PATH.exists() or not META_PATH.exists():
    train_model(DEFAULT_CSV_PATH)

PREDICTOR = Predictor()
EXPLAINER = DemandExplainer(PREDICTOR)
OPTIMIZER = FleetOptimizer(predictor=PREDICTOR)
SCHEDULER = DynamicHeadwayScheduler()

CAL_MAP = {"normal": "normal", "exam": "sinav", "holiday": "tatil"}
DIR_MAP = {"go": "gidis", "back": "donus"}


# 1) bootstrap_admin_and_seed() içinden sahte vehicles ve daily_stats eklemelerini kaldır:
def bootstrap_admin_and_seed() -> None:
    con = connect()
    if not con.execute("SELECT 1 FROM users LIMIT 1").fetchone():
        user = os.getenv("ROTA_ADMIN_USER", "admin")
        pw = os.getenv("ROTA_ADMIN_PASSWORD", "admin123")
        salt, h = hash_password(pw)
        con.execute("INSERT INTO users VALUES(?,?,?)", (user, salt, h))
        print(f"\n*** Yönetici hesabı hazır -> Kullanıcı: {user} | Şifre: {pw} ***\n")

    if STOPS_CSV_PATH.exists():
        df_stops = pd.read_csv(STOPS_CSV_PATH)
        for row in df_stops.to_dict(orient="records"):
            con.execute(
                "UPDATE stops SET name=? WHERE id=?",
                (str(row["ad"]), str(row["durak_id"])),
            )
    con.commit()
    con.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    bootstrap_admin_and_seed()
    yield


app = FastAPI(title="ROTA AI · Erzincan Akıllı Ulaşım API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=C.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

DB = Depends(get_db)
Admin = Depends(require_admin)


# ---------- şemalar ----------
class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class Params(BaseModel):
    line: Line
    direction: Literal["go", "back"]
    calendar: Literal["normal", "exam", "holiday"] = "normal"
    hour: int = Field(ge=7, le=22)
    temperature: float = Field(ge=-40, le=50)
    rain: float = Field(ge=0, le=100)

    def ctx(self) -> M.Ctx:
        return M.Ctx(**self.model_dump())


class PredictIn(BaseModel):
    durak_id: str = Field(pattern=r"^D\d{2}$")
    hat_id: Line
    yon: Literal["gidis", "donus"]
    universite_durumu: Literal["normal", "sinav", "tatil"] = "normal"
    saat: int = Field(ge=7, le=22)
    haftanin_gunu: int = Field(ge=0, le=6)
    ay: int = Field(ge=1, le=12)
    resmi_tatil: int = Field(ge=0, le=1)
    sicaklik_c: float = Field(ge=-40, le=50)
    yagis_orani: float = Field(ge=0, le=100)


class VehicleIn(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,10}$")
    plate: str = Field(min_length=3, max_length=20)
    line: Line
    type: VType
    driver: str | None = None
    model_year: int | None = Field(None, ge=1980, le=2100)
    km: int = Field(0, ge=0)
    fuel_pct: int = Field(0, ge=0, le=100)
    next_service: date | None = None
    status: Status = "Beklemede"
    passengers: int = Field(0, ge=0)


class VehiclePatch(BaseModel):
    plate: str | None = Field(None, min_length=3, max_length=20)
    line: Line | None = None
    type: VType | None = None
    driver: str | None = None
    model_year: int | None = Field(None, ge=1980, le=2100)
    km: int | None = Field(None, ge=0)
    fuel_pct: int | None = Field(None, ge=0, le=100)
    next_service: date | None = None
    status: Status | None = None
    passengers: int | None = Field(None, ge=0)


class ObsIn(BaseModel):
    ts: datetime
    line: Line
    direction: Literal["go", "back"]
    stop_id: str = Field(pattern=r"^D\d{2}$")
    passengers: int = Field(ge=0, le=200)
    boardings: int | None = Field(None, ge=0)
    temperature: float | None = Field(None, ge=-40, le=50)
    rain: float | None = Field(None, ge=0, le=100)
    calendar: Literal["normal", "exam", "holiday"] = "normal"
    holiday: int = Field(0, ge=0, le=1)


class DailyIn(BaseModel):
    date: date
    passengers: int = Field(ge=0)
    extra_trips: int = Field(0, ge=0)
    fuel_saved_l: float = 0
    peak_stop: str | None = None


class StopIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def _xgb_corridor_loads(
    hat_id: str,
    yon: str,
    uni: str,
    saat: int,
    dow: int,
    ay: int,
    tatil: int,
    sicaklik: float,
    yagis_pct: float,
) -> list[int]:
    records = [
        {
            "durak_id": f"D{i:02d}",
            "hat_id": hat_id,
            "yon": yon,
            "universite_durumu": uni,
            "saat": saat,
            "haftanin_gunu": dow,
            "ay": ay,
            "resmi_tatil": tatil,
            "sicaklik_c": sicaklik,
            "yagis_orani": min(1.0, max(0.0, yagis_pct / 100.0)),
        }
        for i in range(1, C.STOP_COUNT + 1)
    ]
    boardings = PREDICTOR.predict_batch(records)
    if yon == "donus":
        boardings = boardings[::-1]

    alighting_rate = 0.07 if yon == "gidis" else 0.16
    onboard = 0
    loads: list[int] = []
    for idx, b in enumerate(boardings):
        alight = round(onboard * alighting_rate) if idx > 0 else 0
        onboard = max(0, onboard - alight + b)
        loads.append(int(onboard))
    return loads


# ---------- genel ----------
@app.get("/api/health")
def health(db: sqlite3.Connection = DB):
    n = db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    return {"ok": True, "model_version": PREDICTOR.version, "observations": n, "mode": "model"}


@app.get("/api/stops")
def stops(db: sqlite3.Connection = DB):
    return rows(db.execute("SELECT id,name,seq FROM stops ORDER BY seq"))


@app.get("/api/routes-meta")
def routes_meta():
    """Hat bazlı gerçek durak sıralarını ve durak adlarını döner."""
    routes_out = {}
    for hat_id, cfg in ROUTE_CONFIGS.items():
        donus_ids = cfg["stops_from_campus"]
        gidis_ids = donus_ids[::-1]
        routes_out[hat_id] = {
            "name": cfg["name"],
            "gidis": [{"id": d, "name": OPTIMIZER.stop_names.get(d, d)} for d in gidis_ids],
            "donus": [{"id": d, "name": OPTIMIZER.stop_names.get(d, d)} for d in donus_ids],
        }
    return routes_out


@app.post("/api/predict")
def predict(p: PredictIn):
    """Yolcu sayfası: gerçek hat güzergâhı, gerçek AI sefer saatleri, gerçek doluluk ve gün içi profil."""
    rain_ratio = min(1.0, max(0.0, p.yagis_orani / 100.0))
    ordered_stops = OPTIMIZER.get_ordered_stops(p.hat_id, p.yon)
    selected_stop = p.durak_id if p.durak_id in ordered_stops else ordered_stops[0]

    opt_res = OPTIMIZER.optimize_route_hour(
        hat_id=p.hat_id,
        yon=p.yon,
        saat=p.saat,
        haftanin_gunu=p.haftanin_gunu,
        ay=p.ay,
        universite_durumu=p.universite_durumu,
        resmi_tatil=p.resmi_tatil,
        sicaklik_c=p.sicaklik_c,
        yagis_orani=rain_ratio,
        include_shap=False,
    )
    sched_res = SCHEDULER.schedule_from_optimization_result(opt_res)

    stop_idx = ordered_stops.index(selected_stop)
    stop_map = {s["durak_id"]: s for s in opt_res.stop_breakdown}
    cap = sched_res.vehicle_capacity

    # Seçili durağa kadar biriken yoğunluk oranı
    cur_info = stop_map.get(selected_stop)
    corridor_ratio = (
        (cur_info["cumulative_onboard"] / opt_res.peak_onboard_load)
        if (cur_info and opt_res.peak_onboard_load > 0)
        else 0.70
    )
    corridor_ratio = min(1.0, max(0.25, corridor_ratio))

    # Hat başından seçili durağa tahmini varış süresi (durak başı ~1.8 dk)
    travel_offset_min = int(round(stop_idx * 1.8))

    target_peak_at_stop = (
        cur_info["peak_bus_load"]
        if cur_info
        else opt_res.peak_onboard_load * corridor_ratio
    )
    max_slot_load = max(
        (s["expected_peak_load"] for s in sched_res.trips), default=1.0
    )

    trips_out = []
    for idx, slot in enumerate(sched_res.trips):
        slot_ratio = (
            slot["expected_peak_load"] / max_slot_load if max_slot_load > 0 else 1.0
        )
        est_load = target_peak_at_stop * slot_ratio
        occ = min(110, round((est_load / cap) * 100))
        arr_total = p.saat * 60 + slot["departure_minute"] + travel_offset_min
        arr_time = f"{(arr_total // 60) % 24:02d}:{arr_total % 60:02d}"
        is_extra = opt_res.extra_trips > 0 and idx >= opt_res.baseline_trips
        trips_out.append(
            {
                "time": arr_time,
                "origin_time": slot["departure_time"],
                "occ": occ,
                "extra": is_extra,
                "vehicle": BUS_SPECS[opt_res.ai_vehicle_type]["label"],
            }
        )

    # Seçili duraktan hat sonuna kadar gerçek durak doluluk zinciri
    route_stops = []
    for d_id in ordered_stops[stop_idx:]:
        info = stop_map.get(d_id)
        occ = min(110, round((info["peak_bus_load"] / cap) * 100)) if info else 5
        route_stops.append(
            {
                "id": d_id,
                "name": OPTIMIZER.stop_names.get(d_id, d_id),
                "occ": occ,
            }
        )

    # Akıllı yolcu tavsiyesi
    if trips_out:
        first_trip = trips_out[0]
        best_trip = min(trips_out, key=lambda x: x["occ"])
        if opt_res.extra_trips > 0:
            tip = (
                f"Yoğun saat nedeniyle +{opt_res.extra_trips} AI ek sefer tanımlandı. "
                f"En rahat araç {best_trip['time']} seferi (%{best_trip['occ']} doluluk, {best_trip['vehicle']})."
            )
        elif first_trip["occ"] >= 80 and best_trip["time"] != first_trip["time"]:
            tip = (
                f"{first_trip['time']} seferi %{first_trip['occ']} dolu; "
                f"{best_trip['time']} seferini tercih ederseniz daha rahat yolculuk edersiniz."
            )
        else:
            tip = (
                f"Yığılma görünmüyor. {first_trip['time']} seferi ({first_trip['vehicle']}) "
                f"%{first_trip['occ']} dolulukla konforlu durumda."
            )
    else:
        tip = "Seçilen saat dilimi için aktif sefer bulunamadı."

    # Gün içi (07:00 - 22:00) gerçek XGBoost saatlik talep profili
    day_series = PREDICTOR.predict_day(
        durak_id=selected_stop,
        hat_id=p.hat_id,
        yon=p.yon,
        universite_durumu=p.universite_durumu,
        haftanin_gunu=p.haftanin_gunu,
        ay=p.ay,
        resmi_tatil=p.resmi_tatil,
        sicaklik_c=p.sicaklik_c,
        yagis_orani=rain_ratio,
        start_hour=7,
        end_hour=22,
    )

    train_rows = PREDICTOR.metadata.get("metrics", {}).get("train_rows", 5000)
    return {
        "selected_stop_id": selected_stop,
        "selected_stop_name": OPTIMIZER.stop_names.get(selected_stop, selected_stop),
        "tip": tip,
        "trips": trips_out,
        "stop_breakdown": route_stops,
        "hourly_demand": day_series,
        "source": "model",
        "data_points": train_rows,
    }


# ---------- oturum ----------
_fails: dict[str, list[float]] = {}


@app.post("/api/auth/login")
def login(body: LoginIn, request: Request, db: sqlite3.Connection = DB):
    ip = request.client.host if request.client else "?"
    recent = [t for t in _fails.get(ip, []) if time.time() - t < 300]
    if len(recent) >= 5:
        raise HTTPException(429, "Çok fazla hatalı deneme. Birkaç dakika sonra tekrar deneyin.")
    r = db.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
    salt, h = (r["salt"], r["pw_hash"]) if r else (b"0" * 16, b"0" * 32)
    if not (check_password(body.password, salt, h) and r):
        _fails[ip] = recent + [time.time()]
        raise HTTPException(401, "Kullanıcı adı veya şifre hatalı.")
    _fails.pop(ip, None)
    return {"token": make_token(r["username"]), "expires_in": C.TOKEN_TTL, "username": r["username"]}


@app.get("/api/auth/me")
def me(user: str = Admin):
    return {"username": user}


@app.post("/api/optimize-hour")
def optimize_hour(p: Params, _: str = Admin):
    yon = DIR_MAP[p.direction]
    uni = CAL_MAP[p.calendar]
    opt_res = OPTIMIZER.optimize_route_hour(
        hat_id=p.line,
        yon=yon,
        saat=p.hour,
        haftanin_gunu=0,
        ay=12,
        universite_durumu=uni,
        resmi_tatil=1 if p.calendar == "holiday" else 0,
        sicaklik_c=p.temperature,
        yagis_orani=min(1.0, max(0.0, p.rain / 100.0)),
        include_shap=True,
    )
    sched = SCHEDULER.schedule_from_optimization_result(opt_res)

    fixed = [
        f"{p.hour:02d}:{int(round(60.0 * k / opt_res.baseline_trips)):02d}"
        for k in range(opt_res.baseline_trips)
    ]

    stops_detail = [
        {
            "id": s["durak_id"],
            "name": s["durak_adi"],
            "load": round(s["peak_bus_load"]),
        }
        for s in opt_res.stop_breakdown
    ]
    loads = [s["load"] for s in stops_detail]

    raw_reasons = (
        getattr(opt_res, "shap_reasons", None)
        or getattr(opt_res, "top_reasons", None)
        or (opt_res.explanation.get("contributions") if getattr(opt_res, "explanation", None) else None)
    )
    if not raw_reasons:
        exp = EXPLAINER.explain_record(
            {
                "durak_id": opt_res.bottleneck_stop_id,
                "hat_id": p.line,
                "yon": yon,
                "universite_durumu": uni,
                "saat": p.hour,
                "haftanin_gunu": 0,
                "ay": 12,
                "resmi_tatil": 1 if p.calendar == "holiday" else 0,
                "sicaklik_c": p.temperature,
                "yagis_orani": min(1.0, max(0.0, p.rain / 100.0)),
            },
            top_k=5,
        )
        raw_reasons = exp.get("contributions", [])

    shap_pairs = [
        [f"{r['label']} ({r['display_value']})", r["shap_value"]]
        for r in raw_reasons[:5]
    ]
    train_rows = PREDICTOR.metadata.get("metrics", {}).get("train_rows", 70000)

    return {
        "loads": loads,
        "stops_detail": stops_detail,
        "shap": shap_pairs,
        "fixed_departures": fixed,
        "dynamic_departures": sched.dynamic_departures,
        "bottleneck_stop_name": f"{opt_res.bottleneck_stop_id} · {opt_res.bottleneck_stop_name}",
        "ai_vehicle_type": opt_res.ai_vehicle_type,
        "data_points": train_rows,
        "source": "model",
        "model_version": PREDICTOR.version,
    }


# 2) simulate_day() çıktısına günlük/aylık TL ve midibüs verilerini ekle:
@app.post("/api/simulate-day")
def simulate_day(p: Params, _: str = Admin):
    yon = DIR_MAP[p.direction]
    uni = CAL_MAP[p.calendar]
    report = OPTIMIZER.simulate_daily_fleet(
        hat_id=p.line,
        yon=yon,
        haftanin_gunu=0,
        ay=12,
        universite_durumu=uni,
        resmi_tatil=1 if p.calendar == "holiday" else 0,
        sicaklik_c=p.temperature,
        yagis_orani=min(1.0, max(0.0, p.rain / 100.0)),
        start_hour=7,
        end_hour=22,
    )
    daily_fuel = float(
        report.get("daily_fuel_saved_liters")
        or report.get("net_fuel_saved_liters")
        or 0.0
    )
    daily_tl = float(
        report.get("daily_cost_saved_tl")
        or report.get("net_cost_saved_tl")
        or 0.0
    )
    return {
        "prevented_stranded": int(
            report.get("prevented_stranded")
            or report.get("total_prevented_stranded")
            or 0
        ),
        "daily_fuel_l": round(max(0.0, daily_fuel), 1),
        "daily_tl": round(max(0.0, daily_tl), 0),
        "monthly_fuel_l": round(
            max(0.0, float(report.get("monthly_projected_fuel_liters") or daily_fuel * 30.0)),
            1,
        ),
        "monthly_tl": round(
            max(0.0, float(report.get("monthly_projected_tl") or daily_tl * 30.0)),
            0,
        ),
        "midibus_hours": int(report.get("midibus_offpeak_hours") or 0),
    }


# ---------- yönetici: veri ----------
@app.put("/api/stops/{stop_id}")
def rename_stop(stop_id: str, b: StopIn, _: str = Admin, db: sqlite3.Connection = DB):
    if not db.execute("UPDATE stops SET name=? WHERE id=?", (b.name, stop_id)).rowcount:
        raise HTTPException(404, "Durak bulunamadı")
    return {"id": stop_id, "name": b.name}


@app.get("/api/history")
def history(days: int = Query(7, ge=1, le=90), _: str = Admin, db: sqlite3.Connection = DB):
    return rows(db.execute(
        "SELECT * FROM (SELECT * FROM daily_stats ORDER BY date DESC LIMIT ?) ORDER BY date", (days,)))


@app.post("/api/daily-stats", status_code=201)
def upsert_daily(b: DailyIn, _: str = Admin, db: sqlite3.Connection = DB):
    db.execute("INSERT OR REPLACE INTO daily_stats VALUES(?,?,?,?,?)",
               (b.date.isoformat(), b.passengers, b.extra_trips, b.fuel_saved_l, b.peak_stop))
    return b


@app.get("/api/vehicles")
def vehicles(_: str = Admin, db: sqlite3.Connection = DB):
    return rows(db.execute("SELECT * FROM vehicles ORDER BY id"))


def _check_load(passengers: int, cap: int):
    if passengers > cap:
        raise HTTPException(422, f"Yolcu sayısı araç kapasitesini ({cap}) aşamaz")


@app.post("/api/vehicles", status_code=201)
def add_vehicle(v: VehicleIn, _: str = Admin, db: sqlite3.Connection = DB):
    cap = C.CAPACITY[v.type]
    _check_load(v.passengers, cap)
    try:
        db.execute(
            "INSERT INTO vehicles(id,plate,line,type,capacity,driver,model_year,km,fuel_pct,next_service,status,passengers)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (v.id, v.plate, v.line, v.type, cap, v.driver, v.model_year, v.km, v.fuel_pct,
             v.next_service.isoformat() if v.next_service else None, v.status, v.passengers))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Bu araç numarası veya plaka zaten kayıtlı")
    return {**v.model_dump(mode="json"), "capacity": cap}


@app.patch("/api/vehicles/{vid}")
def patch_vehicle(vid: str, v: VehiclePatch, _: str = Admin, db: sqlite3.Connection = DB):
    cur = db.execute("SELECT * FROM vehicles WHERE id=?", (vid,)).fetchone()
    if not cur:
        raise HTTPException(404, "Araç bulunamadı")
    ch = v.model_dump(mode="json", exclude_unset=True)
    if "type" in ch:
        if ch["type"] is None:
            raise HTTPException(422, "type boş olamaz")
        ch["capacity"] = C.CAPACITY[ch["type"]]
    _check_load(ch.get("passengers", cur["passengers"]), ch.get("capacity", cur["capacity"]))
    if ch:
        cols = ", ".join(f"{k}=?" for k in ch)
        try:
            db.execute(f"UPDATE vehicles SET {cols} WHERE id=?", (*ch.values(), vid))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Bu plaka başka bir araçta kayıtlı")
    return dict(db.execute("SELECT * FROM vehicles WHERE id=?", (vid,)).fetchone())


@app.delete("/api/vehicles/{vid}", status_code=204)
def delete_vehicle(vid: str, _: str = Admin, db: sqlite3.Connection = DB):
    if not db.execute("DELETE FROM vehicles WHERE id=?", (vid,)).rowcount:
        raise HTTPException(404, "Araç bulunamadı")


@app.post("/api/observations", status_code=201)
def add_observations(items: list[ObsIn], _: str = Admin, db: sqlite3.Connection = DB):
    if not 0 < len(items) <= 5000:
        raise HTTPException(422, "1-5000 kayıt gönderin")
    known = {r[0] for r in db.execute("SELECT id FROM stops")}
    bad = {o.stop_id for o in items} - known
    if bad:
        raise HTTPException(422, f"Bilinmeyen durak: {', '.join(sorted(bad))}")
    db.executemany(
        "INSERT INTO observations(ts,line,direction,stop_id,passengers,boardings,hour,dow,month,temperature,rain,calendar,holiday)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(o.ts.isoformat(), o.line, o.direction, o.stop_id, o.passengers, o.boardings, o.ts.hour,
          o.ts.weekday(), o.ts.month, o.temperature, o.rain, o.calendar, o.holiday) for o in items])
    return {"inserted": len(items)}


# ---------- statik siteler (en sonda) ----------
if C.WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=C.WEB_DIR, html=True), name="web")
from dataclasses import asdict
import datetime as dt
import json
from pathlib import Path
import shutil
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

from hackathon.ai.constants import (
    DEFAULT_CSV_PATH,
    DRIFT_MAE_THRESHOLD,
    LEARNING_LOG_PATH,
    META_PATH,
    MODEL_PATH,
    REPLAY_BUFFER_PATH,
    STOPS_CSV_PATH,
    VERSIONS_DIR,
)
from hackathon.ai.drift import DriftGuard
from hackathon.ai.explainer import DemandExplainer
from hackathon.ai.predict import Predictor
from hackathon.ai.train import _update_replay_buffer, train_model
from hackathon.core.constants import BUS_SPECS, DIESEL_PRICE_TL, ROUTE_CONFIGS
from hackathon.core.optimizer import FleetOptimizer
from hackathon.core.scheduler import DynamicHeadwayScheduler

UI_DIR = Path(__file__).resolve().parents[1] / "ui"


# ==============================================================================
# PYDANTIC İSTEK ŞEMALARI
# ==============================================================================
class ScenarioRequest(BaseModel):
    hat_id: Literal["14A", "14B"] = "14A"
    yon: Literal["gidis", "donus"] = "gidis"
    saat: int = Field(default=8, ge=0, le=23)
    haftanin_gunu: int = Field(default=0, ge=0, le=6)
    ay: int = Field(default=12, ge=1, le=12)
    universite_durumu: Literal["normal", "sinav", "tatil"] = "normal"
    resmi_tatil: int = Field(default=0, ge=0, le=1)
    sicaklik_c: float = Field(default=-6.0, ge=-35.0, le=45.0)
    yagis_orani: float = Field(default=0.6, ge=0.0, le=1.0)
    include_shap: bool = True


class DailySimulationRequest(BaseModel):
    hat_id: Literal["14A", "14B"] = "14B"
    yon: Literal["gidis", "donus"] = "gidis"
    haftanin_gunu: int = Field(default=2, ge=0, le=6)
    ay: int = Field(default=11, ge=1, le=12)
    universite_durumu: Literal["normal", "sinav", "tatil"] = "normal"
    resmi_tatil: int = Field(default=0, ge=0, le=1)
    sicaklik_c: float = Field(default=6.0, ge=-35.0, le=45.0)
    yagis_orani: float = Field(default=0.1, ge=0.0, le=1.0)
    start_hour: int = Field(default=7, ge=0, le=22)
    end_hour: int = Field(default=22, ge=1, le=23)


class PassengerViewRequest(BaseModel):
    hat_id: Literal["14A", "14B"] = "14A"
    yon: Literal["gidis", "donus"] = "gidis"
    durak_id: str = "D08"
    saat: int = Field(default=8, ge=0, le=23)
    haftanin_gunu: int = Field(default=0, ge=0, le=6)
    ay: int = Field(default=12, ge=1, le=12)
    universite_durumu: Literal["normal", "sinav", "tatil"] = "normal"
    resmi_tatil: int = Field(default=0, ge=0, le=1)
    sicaklik_c: float = Field(default=-6.0, ge=-35.0, le=45.0)
    yagis_orani: float = Field(default=0.6, ge=0.0, le=1.0)


class DriftDemoRequest(BaseModel):
    scenario: Literal["transient_anomaly", "concept_drift"] = "transient_anomaly"
    hat_id: Literal["14A", "14B"] = "14A"


# ==============================================================================
# YARDIMCI DEMO VERİ ÜRETİCİLERİ
# ==============================================================================
def _build_drift_demo_batch(
    predictor: Predictor,
    scenario: Literal["transient_anomaly", "concept_drift"],
    hat_id: str,
) -> pd.DataFrame:
    """Canlı jüri sunumu için gerçekçi gözlem verisi üretir."""
    stops = ROUTE_CONFIGS[hat_id]["stops_from_campus"][::-1][:6]
    base_rows: list[dict[str, Any]] = []

    if scenario == "transient_anomaly":
        for hour in (19, 20, 21):
            for d_id in stops:
                base_rows.append(
                    {
                        "tarih": "2026-12-15",
                        "durak_id": d_id,
                        "hat_id": hat_id,
                        "yon": "donus",
                        "universite_durumu": "normal",
                        "saat": hour,
                        "haftanin_gunu": 1,
                        "ay": 12,
                        "resmi_tatil": 0,
                        "sicaklik_c": 1.0,
                        "yagis_orani": 0.1,
                    }
                )
        preds = predictor.predict_batch(base_rows)
        for row, pred in zip(base_rows, preds):
            row["yolcu_sayisi"] = int(pred + 24)
        return pd.DataFrame(base_rows)

    # 3 günlük kalıcı değişim: Yeni KYK yurdu açıldı (+14 yolcu kalıcı artış + 2 sensör hatası)
    for day_idx, date_str in enumerate(("2026-12-16", "2026-12-17", "2026-12-18")):
        for hour in (7, 8, 9, 17):
            for d_id in stops[:5]:
                base_rows.append(
                    {
                        "tarih": date_str,
                        "durak_id": d_id,
                        "hat_id": hat_id,
                        "yon": "gidis" if hour < 12 else "donus",
                        "universite_durumu": "normal",
                        "saat": hour,
                        "haftanin_gunu": (2 + day_idx) % 7,
                        "ay": 12,
                        "resmi_tatil": 0,
                        "sicaklik_c": -3.0,
                        "yagis_orani": 0.2,
                    }
                )
    preds = predictor.predict_batch(base_rows)
    for idx, (row, pred) in enumerate(zip(base_rows, preds)):
        row["yolcu_sayisi"] = int(pred + 14)
        # MAD uç değer filtresini göstermek için 2 adet bozuk validatör okuması ekle
        if idx in (3, 27):
            row["yolcu_sayisi"] = 185

    return pd.DataFrame(base_rows)


# ==============================================================================
# FASTAPI UYGULAMASI
# ==============================================================================
def create_app() -> FastAPI:
    application = FastAPI(
        title="ROTA AI — Erzincan Akıllı Ulaşım & Filo Optimizasyon API",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Model yoksa ilk açılışta temel v1 modelini eğit
    if not MODEL_PATH.exists() or not META_PATH.exists():
        train_model(DEFAULT_CSV_PATH)

    predictor = Predictor()
    optimizer = FleetOptimizer(predictor=predictor)
    scheduler = DynamicHeadwayScheduler()
    explainer = DemandExplainer(predictor=predictor)
    drift_guard = DriftGuard(meta_path=META_PATH)

    stops_df = pd.read_csv(STOPS_CSV_PATH) if STOPS_CSV_PATH.exists() else pd.DataFrame()
    stops_catalog = stops_df.to_dict(orient="records") if not stops_df.empty else []

    if UI_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_ui() -> Any:
        index_file = UI_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {
            "message": "ROTA AI API aktif. Arayüz için src/hackathon/ui/index.html ekleyin.",
            "docs": "/docs",
        }

    @application.get("/api/init")
    def get_initial_state() -> dict[str, Any]:
        """Arayüz ilk açılışında hat, durak, araç ve aktif model bilgilerini döner."""
        logs = (
            json.loads(LEARNING_LOG_PATH.read_text(encoding="utf-8"))
            if LEARNING_LOG_PATH.exists()
            else []
        )

        # Küresel SHAP önem sırası (örneklem üzerinden hızlı hesap)
        global_imp: list[dict[str, Any]] = []
        if DEFAULT_CSV_PATH.exists():
            sample_df = pd.read_csv(DEFAULT_CSV_PATH).sample(n=250, random_state=42)
            global_imp = explainer.global_importance(sample_df)

        return {
            "model": {
                "version": predictor.version,
                "metrics": predictor.metadata.get("metrics", {}),
                "last_updated": predictor.metadata.get("last_updated"),
                "drift_mae_threshold": DRIFT_MAE_THRESHOLD,
            },
            "routes": ROUTE_CONFIGS,
            "bus_specs": BUS_SPECS,
            "diesel_price_tl": DIESEL_PRICE_TL,
            "stops": stops_catalog,
            "global_importance": global_imp,
            "learning_log": logs[-10:],
        }

    @application.post("/api/optimize-hour")
    def optimize_hour(req: ScenarioRequest) -> dict[str, Any]:
        """Admin Komuta Merkezi: Saatlik darboğaz, SHAP ve dinamik kalkış dakikaları."""
        try:
            opt_res = optimizer.optimize_route_hour(
                hat_id=req.hat_id,
                yon=req.yon,
                saat=req.saat,
                haftanin_gunu=req.haftanin_gunu,
                ay=req.ay,
                universite_durumu=req.universite_durumu,
                resmi_tatil=req.resmi_tatil,
                sicaklik_c=req.sicaklik_c,
                yagis_orani=req.yagis_orani,
                include_shap=req.include_shap,
            )
            sched_res = scheduler.schedule_from_optimization_result(opt_res)

            # Orijinal belediye sefer sayısındaki sabit kalkış saatlerini de kıyas için ekle
            baseline_fixed_departures = [
                f"{req.saat:02d}:{int(round(60.0 * k / opt_res.baseline_trips)):02d}"
                for k in range(opt_res.baseline_trips)
            ]

            payload = asdict(opt_res)
            payload["model_version"] = predictor.version
            payload["baseline_fixed_departures"] = baseline_fixed_departures
            payload["schedule"] = sched_res.to_dict()
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/simulate-day")
    def simulate_day(req: DailySimulationRequest) -> dict[str, Any]:
        """07:00 - 22:00 arası günlük ve aylık bütçe/yakıt simülasyonu."""
        try:
            report = optimizer.simulate_daily_fleet(
                hat_id=req.hat_id,
                yon=req.yon,
                haftanin_gunu=req.haftanin_gunu,
                ay=req.ay,
                universite_durumu=req.universite_durumu,
                resmi_tatil=req.resmi_tatil,
                sicaklik_c=req.sicaklik_c,
                yagis_orani=req.yagis_orani,
                start_hour=req.start_hour,
                end_hour=req.end_hour,
            )
            report["model_version"] = predictor.version
            return report
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/passenger-view")
    def passenger_view(req: PassengerViewRequest) -> dict[str, Any]:
        """Vatandaş/Yolcu Ekranı: Seçili durak için AI optimize seferler ve doluluk durumu."""
        ordered_stops = optimizer.get_ordered_stops(req.hat_id, req.yon)
        if req.durak_id not in ordered_stops:
            raise HTTPException(
                status_code=400,
                detail=f"{req.durak_id} durağı {req.hat_id} hattında yer almıyor.",
            )

        opt_res = optimizer.optimize_route_hour(
            hat_id=req.hat_id,
            yon=req.yon,
            saat=req.saat,
            haftanin_gunu=req.haftanin_gunu,
            ay=req.ay,
            universite_durumu=req.universite_durumu,
            resmi_tatil=req.resmi_tatil,
            sicaklik_c=req.sicaklik_c,
            yagis_orani=req.yagis_orani,
            include_shap=False,
        )
        sched_res = scheduler.schedule_from_optimization_result(opt_res)

        stop_idx = ordered_stops.index(req.durak_id)
        remaining_stops = ordered_stops[stop_idx:]
        stop_map = {s["durak_id"]: s for s in opt_res.stop_breakdown}

        # Seçili durağa kadar biriken doluluk oranını sefer slotlarına yansıt
        selected_stop_info = stop_map.get(req.durak_id)
        corridor_ratio = (
            (selected_stop_info["cumulative_onboard"] / opt_res.peak_onboard_load)
            if (selected_stop_info and opt_res.peak_onboard_load > 0)
            else 0.75
        )
        corridor_ratio = min(1.0, max(0.25, corridor_ratio))

        # Hat başından ilgili durağa tahmini varış süresi (durak başı ~1.8 dk)
        travel_offset_min = int(round(stop_idx * 1.8))

        upcoming_buses: list[dict[str, Any]] = []
        for slot in sched_res.trips:
            est_load = round(slot["expected_peak_load"] * corridor_ratio, 1)
            occ_pct = min(100.0, round((est_load / sched_res.vehicle_capacity) * 100, 1))
            arr_total_min = req.saat * 60 + slot["departure_minute"] + travel_offset_min
            arr_h = (arr_total_min // 60) % 24
            arr_m = arr_total_min % 60

            if occ_pct >= 85:
                comfort = "YOĞUN"
            elif occ_pct >= 55:
                comfort = "DENGELİ"
            else:
                comfort = "RAHAT"

            upcoming_buses.append(
                {
                    "trip_no": slot["trip_no"],
                    "origin_departure_time": slot["departure_time"],
                    "estimated_stop_arrival": f"{arr_h:02d}:{arr_m:02d}",
                    "vehicle_type": opt_res.ai_vehicle_type,
                    "vehicle_label": BUS_SPECS[opt_res.ai_vehicle_type]["label"],
                    "capacity": sched_res.vehicle_capacity,
                    "estimated_onboard": est_load,
                    "occupancy_pct": occ_pct,
                    "comfort_status": comfort,
                    "avg_wait_min": slot["avg_passenger_wait_min"],
                }
            )

        # Yolcuya akıllı tavsiye üret
        if upcoming_buses:
            best_bus = min(upcoming_buses, key=lambda b: b["occupancy_pct"])
            first_bus = upcoming_buses[0]
            if opt_res.extra_trips > 0:
                advisory = (
                    f"Yoğun saat nedeniyle hattınıza +{opt_res.extra_trips} AI ek sefer tanımlandı. "
                    f"En rahat araç {best_bus['estimated_stop_arrival']} seferi (%{best_bus['occupancy_pct']:.0f} doluluk)."
                )
            elif first_bus["occupancy_pct"] > 75 and best_bus["trip_no"] != first_bus["trip_no"]:
                advisory = (
                    f"{first_bus['estimated_stop_arrival']} aracı %{first_bus['occupancy_pct']:.0f} dolu; "
                    f"{best_bus['estimated_stop_arrival']} seferinde yer bulma ihtimaliniz daha yüksek."
                )
            else:
                advisory = (
                    f"Sıradaki {first_bus['estimated_stop_arrival']} seferi ({first_bus['vehicle_label']}) "
                    f"%{first_bus['occupancy_pct']:.0f} dolulukla konforlu durumda."
                )
        else:
            advisory = "Seçilen saat dilimi için aktif sefer bulunamadı."

        route_progress = [
            {
                "durak_id": d_id,
                "durak_adi": optimizer.stop_names.get(d_id, d_id),
                "is_current": d_id == req.durak_id,
                "is_destination": d_id == ordered_stops[-1],
                "status": stop_map[d_id]["status"] if d_id in stop_map else "SON DURAK (İNİŞ)",
                "cumulative_onboard": stop_map[d_id]["cumulative_onboard"] if d_id in stop_map else 0,
            }
            for d_id in remaining_stops
        ]

        return {
            "hat_id": req.hat_id,
            "route_name": ROUTE_CONFIGS[req.hat_id]["name"],
            "yon": req.yon,
            "selected_stop_id": req.durak_id,
            "selected_stop_name": optimizer.stop_names.get(req.durak_id, req.durak_id),
            "advisory": advisory,
            "ai_extra_trips": opt_res.extra_trips,
            "wait_time_saved_min": sched_res.wait_time_saved_min,
            "upcoming_buses": upcoming_buses,
            "route_progress": route_progress,
        }

    @application.post("/api/drift/demo")
    def run_drift_demo(req: DriftDemoRequest) -> dict[str, Any]:
        """Jüri canlı demosu: Geçici anomali engelleme vs. kalıcı kavram kayması öğrenme."""
        obs_df = _build_drift_demo_batch(predictor, req.scenario, req.hat_id)
        result = predictor.observe_with_guard(obs_df, drift_guard=drift_guard)
        result["scenario"] = req.scenario
        result["sample_count"] = int(len(obs_df))
        return result

    @application.post("/api/demo/reset")
    def reset_demo_state() -> dict[str, Any]:
        """Sunum provası sonrası modeli ve DriftGuard durumunu temiz v1 sürümüne döndürür."""
        v1_backup = VERSIONS_DIR / "xgb_demand_v1.json"
        if v1_backup.exists():
            shutil.copy2(v1_backup, MODEL_PATH)
            if META_PATH.exists():
                meta = json.loads(META_PATH.read_text(encoding="utf-8"))
                meta["version"] = 1
                meta["last_updated"] = dt.datetime.now().isoformat(timespec="seconds")
                meta["metrics"].pop("last_incremental_pre_mae", None)
                meta["metrics"].pop("last_incremental_post_mae", None)
                META_PATH.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if DEFAULT_CSV_PATH.exists():
                if REPLAY_BUFFER_PATH.exists():
                    REPLAY_BUFFER_PATH.unlink()
                df_base = pd.read_csv(DEFAULT_CSV_PATH).sample(n=4000, random_state=42)
                _update_replay_buffer(df_base)
            if LEARNING_LOG_PATH.exists():
                logs = json.loads(LEARNING_LOG_PATH.read_text(encoding="utf-8"))
                base_logs = [item for item in logs if item.get("event") == "BASE_TRAINING"]
                LEARNING_LOG_PATH.write_text(
                    json.dumps(base_logs[:1], ensure_ascii=False, indent=2), encoding="utf-8"
                )
        else:
            train_model(DEFAULT_CSV_PATH)

        drift_guard.reset_state()
        predictor.reload()

        return {
            "reset": True,
            "version": predictor.version,
            "metrics": predictor.metadata.get("metrics", {}),
        }

    return application


app = create_app()
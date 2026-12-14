"""
Sefer × Durak Doluluk Matrisi.

Optimizer saatlik araç içi birikimi (durak durak), scheduler ise saat içi
yolcu geliş eğrisine göre her seferin talep payını verir. İkisi çarpılarak
her seferin her duraktaki tahmini yükü ve doluluk yüzdesi bulunur.

Hem MEVCUT sabit tarife hem AI planı aynı pik dalga ("surge") varsayımıyla
hesaplanır; böylece yoğun saatlerdeki yığılma gizlenmez ve iki plan
karşılaştırılabilir.
"""
from __future__ import annotations

from typing import Any

from .constants import BUS_SPECS
from .optimizer import HourlyOptimizationResult
from .scheduler import DynamicHeadwayScheduler


# Yolcu açısından doluluk seviyesi (koltuk ve konfor sınırına göre)
LEVELS = ("RAHAT", "AYAKTA YOLCU VAR", "KRİTİK YOĞUN", "KAPASİTE AŞIMI")


def _status(load: float, capacity: int, comfortable: int, seated: int) -> str:
    if load > capacity:
        return "KAPASİTE AŞIMI"
    if load > comfortable:
        return "KRİTİK YOĞUN"
    if load > seated:
        return "AYAKTA YOLCU VAR"
    return "RAHAT"


def _plan(
    opt: HourlyOptimizationResult,
    minutes: list[int],
    vehicle_type: str,
    scheduler: DynamicHeadwayScheduler,
    peak_minute: float,
) -> dict[str, Any]:
    spec = BUS_SPECS[vehicle_type]
    cap, comfort = int(spec["capacity"]), int(spec["comfortable_limit"])
    seated = int(spec.get("seated", round(cap * 0.35)))
    metrics = scheduler.plan_metrics(minutes, "surge", peak_minute)
    shares = metrics["shares"]
    onboard = [s["cumulative_onboard"] for s in opt.stop_breakdown]

    trips = []
    for minute, share, wait in zip(minutes, shares, metrics["per_trip_wait_min"]):
        loads = [round(c * share, 1) for c in onboard]
        peak = max(loads) if loads else 0.0
        trips.append(
            {
                "departure_minute": minute,
                "departure_time": f"{opt.saat:02d}:{minute:02d}",
                "demand_share": round(share, 4),
                "stop_loads": loads,
                "stop_occupancy_pct": [round(l / cap * 100) for l in loads],
                "peak_load": peak,
                "peak_occupancy_pct": round(peak / cap * 100),
                "stop_status": [_status(l, cap, comfort, seated) for l in loads],
                "status": _status(peak, cap, comfort, seated),
                "avg_wait_min": round(wait, 2),
            }
        )
    busiest = max(trips, key=lambda t: t["peak_load"])
    return {
        "vehicle_type": vehicle_type,
        "vehicle_label": spec["label"],
        "vehicle_capacity": cap,
        "comfortable_limit": comfort,
        "seated": seated,
        "num_trips": len(trips),
        "avg_wait_min": round(metrics["avg_wait_min"], 2),
        "busiest_trip": busiest["departure_time"],
        "busiest_peak_load": busiest["peak_load"],
        "busiest_peak_occupancy_pct": busiest["peak_occupancy_pct"],
        "trips": trips,
    }


def build_occupancy(
    opt: HourlyOptimizationResult,
    scheduler: DynamicHeadwayScheduler,
    peak_minute: float = 18.0,
) -> dict[str, Any]:
    base_n = opt.baseline_trips
    base_minutes = [int(round(60.0 * k / base_n)) for k in range(base_n)]
    # Önerilen planın kalkış dakikaları optimizer ile aynı kaynaktan gelir (tek model)
    ai_minutes = list(getattr(opt, "ai_departure_minutes", None) or [])
    if not ai_minutes:
        sched = scheduler.schedule_from_optimization_result(
            opt, arrival_profile="surge", peak_minute=peak_minute
        )
        ai_minutes = [t["departure_minute"] for t in sched.trips]

    return {
        "hat_id": opt.hat_id,
        "yon": opt.yon,
        "saat": opt.saat,
        "stops": [
            {
                "durak_id": s["durak_id"],
                "durak_adi": s["durak_adi"],
                "predicted_boarding": s["predicted_boarding"],
                "cumulative_onboard": s["cumulative_onboard"],
            }
            for s in opt.stop_breakdown
        ],
        "hourly_onboard_peak": opt.peak_onboard_load,
        "extra_trips": opt.extra_trips,
        "decision_summary": opt.decision_summary,
        "levels": list(LEVELS),
        "baseline": _plan(opt, base_minutes, "standard", scheduler, peak_minute),
        "ai": _plan(opt, ai_minutes, opt.ai_vehicle_type, scheduler, peak_minute),
    }

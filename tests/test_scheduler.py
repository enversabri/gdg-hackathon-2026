import pytest

from hackathon.core.optimizer import FleetOptimizer
from hackathon.core.scheduler import DynamicHeadwayScheduler


def test_uniform_arrivals_preserve_equal_headways_and_queue_theory_wait() -> None:
    scheduler = DynamicHeadwayScheduler(min_headway_min=4)
    res = scheduler.optimize_hour_schedule(
        hat_id="14B",
        yon="gidis",
        saat=14,
        num_trips=4,
        corridor_peak_demand=80.0,
        vehicle_type="midibus",
        arrival_profile="uniform",
    )

    assert res.fixed_departures == ["14:00", "14:15", "14:30", "14:45"]
    assert res.dynamic_departures == ["14:00", "14:15", "14:30", "14:45"]
    # Kuyruk teorisi kimliği: tekdüze gelişlerde ortalama bekleme = headway / 2 = 15 / 2 = 7.5 dk
    assert res.dynamic_avg_wait_min == pytest.approx(7.5, abs=0.1)
    assert res.dynamic_load_std == pytest.approx(0.0, abs=0.1)


def test_peak_surge_compresses_headways_and_reduces_max_load_and_wait() -> None:
    scheduler = DynamicHeadwayScheduler(min_headway_min=4)
    res = scheduler.optimize_hour_schedule(
        hat_id="14A",
        yon="gidis",
        saat=8,
        num_trips=4,
        corridor_peak_demand=160.0,
        vehicle_type="standard",
        arrival_profile="surge",
        peak_minute=18.0,
    )

    # Sabit aralıkta 18. dk civarındaki dalga tek otobüse binerken, dinamik çizelge yükü bölmeli
    assert res.dynamic_departures != res.fixed_departures
    assert res.dynamic_max_bus_load < res.fixed_max_bus_load
    assert res.dynamic_load_std < res.fixed_load_std
    assert res.dynamic_avg_wait_min < res.fixed_avg_wait_min
    assert res.dynamic_overcrowded_trips == 0
    assert res.peak_load_reduction_passengers > 10.0
    assert res.load_balance_improvement_pct > 40.0

    # Kalkış dakikaları kesin artan ve minimum güvenlik aralığına uygun olmalı
    mins = [t["departure_minute"] for t in res.trips]
    assert mins[0] == 0
    assert all(b - a >= 4 for a, b in zip(mins, mins[1:]))
    assert sum(t["expected_peak_load"] for t in res.trips) == pytest.approx(160.0, abs=0.5)

    print(
        f"\n[08:00 14A Çizelge] Sabit: {res.fixed_departures} (Max Yük: {res.fixed_max_bus_load}, "
        f"Ort Bekleme: {res.fixed_avg_wait_min} dk) -> "
        f"Dinamik: {res.dynamic_departures} (Max Yük: {res.dynamic_max_bus_load}, "
        f"Ort Bekleme: {res.dynamic_avg_wait_min} dk)"
    )


def test_integration_with_fleet_optimizer() -> None:
    optimizer = FleetOptimizer()
    scheduler = DynamicHeadwayScheduler()

    hourly = optimizer.optimize_route_hour(
        hat_id="14A",
        yon="gidis",
        saat=8,
        haftanin_gunu=0,
        ay=12,
        universite_durumu="normal",
        sicaklik_c=-6.0,
        yagis_orani=0.60,
        include_shap=False,
    )
    schedule = scheduler.schedule_from_optimization_result(hourly)

    assert schedule.num_trips == hourly.ai_trips
    assert len(schedule.trips) == hourly.ai_trips
    assert schedule.dynamic_max_bus_load <= schedule.fixed_max_bus_load


def test_single_trip_and_invalid_inputs() -> None:
    scheduler = DynamicHeadwayScheduler()
    single = scheduler.optimize_hour_schedule(
        hat_id="14B",
        yon="donus",
        saat=22,
        num_trips=1,
        corridor_peak_demand=18.0,
        vehicle_type="midibus",
    )
    assert single.dynamic_departures == ["22:00"]
    assert single.trips[0]["expected_peak_load"] == pytest.approx(18.0, abs=0.1)

    with pytest.raises(ValueError, match="num_trips"):
        scheduler.optimize_hour_schedule("14B", "gidis", 8, num_trips=0, corridor_peak_demand=50.0)
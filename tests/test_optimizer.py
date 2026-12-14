import pytest

from hackathon.core.optimizer import (
    BUS_SPECS,
    DIESEL_PRICE_TL,
    ROUTE_CONFIGS,
    FleetOptimizer,
)


@pytest.fixture(scope="module")
def optimizer() -> FleetOptimizer:
    return FleetOptimizer()


def test_get_ordered_stops_and_invalid_route(optimizer: FleetOptimizer) -> None:
    stops_donus = optimizer.get_ordered_stops("14A", "donus")
    stops_gidis = optimizer.get_ordered_stops("14A", "gidis")

    assert stops_donus == ROUTE_CONFIGS["14A"]["stops_from_campus"]
    assert stops_gidis == stops_donus[::-1]

    with pytest.raises(ValueError, match="Geçersiz hat_id"):
        optimizer.get_ordered_stops("99Z", "gidis")


def test_optimize_route_hour_peak_bottleneck(optimizer: FleetOptimizer) -> None:
    res = optimizer.optimize_route_hour(
        hat_id="14A",
        yon="gidis",
        saat=8,
        haftanin_gunu=0,
        ay=12,
        universite_durumu="normal",
        resmi_tatil=0,
        sicaklik_c=-6.0,
        yagis_orani=0.60,
        include_shap=True,
    )

    assert res.total_boarding_demand > 0
    assert res.peak_onboard_load <= res.total_boarding_demand
    assert len(res.stop_breakdown) == len(ROUTE_CONFIGS["14A"]["stops_from_campus"]) - 1
    assert sum(s["predicted_boarding"] for s in res.stop_breakdown) == res.total_boarding_demand

    # SHAP darboğaz nedenleri dolu dönmeli
    assert len(res.bottleneck_reasons) == 4
    assert all("yolcu" in r for r in res.bottleneck_reasons)

    # Pik saatte ek sefer atanıp sıkışıklık/mağduriyet azaltılmalı
    assert res.extra_trips >= 1
    assert res.ai_trips == res.baseline_trips + res.extra_trips
    assert res.ai_vehicle_type == "standard"
    assert res.ai_overcrowded_passengers <= res.baseline_overcrowded_passengers
    assert (res.prevented_stranded + res.prevented_overcrowding) > 0

    print(
        f"\n[08:00 14A] Talep: {res.total_boarding_demand} | Darboğaz: {res.bottleneck_stop_id} | "
        f"Karar: {res.ai_vehicle_label}"
    )


def test_optimize_route_hour_offpeak_midibus_savings(optimizer: FleetOptimizer) -> None:
    res = optimizer.optimize_route_hour(
        hat_id="14B",
        yon="gidis",
        saat=22,
        haftanin_gunu=2,
        ay=11,
        universite_durumu="normal",
        sicaklik_c=6.0,
        yagis_orani=0.1,
        include_shap=False,
    )

    assert res.extra_trips == 0
    assert res.ai_vehicle_type == "midibus"
    assert res.ai_capacity == res.ai_trips * BUS_SPECS["midibus"]["capacity"]
    assert res.fuel_saved_liters > 0
    assert res.cost_saved_tl == pytest.approx(res.fuel_saved_liters * DIESEL_PRICE_TL, abs=0.05)


def test_simulate_daily_fleet_consistency(optimizer: FleetOptimizer) -> None:
    rapor = optimizer.simulate_daily_fleet(
        hat_id="14B",
        yon="gidis",
        haftanin_gunu=2,
        ay=11,
        universite_durumu="normal",
        sicaklik_c=6.0,
        yagis_orani=0.1,
        start_hour=7,
        end_hour=22,
    )

    hourly = rapor["hourly_plan"]
    assert len(hourly) == 16  # 07:00 - 22:00 dahil 16 saat dilimi

    assert rapor["total_predicted_passengers"] == sum(h["total_boarding_demand"] for h in hourly)
    assert rapor["extra_peak_trips_added"] == sum(h["extra_trips"] for h in hourly)
    assert rapor["midibus_offpeak_hours"] == sum(
        1 for h in hourly if h["ai_vehicle_type"] == "midibus"
    )
    assert rapor["midibus_offpeak_hours"] > 0
    assert rapor["daily_fuel_saved_liters"] > 0
    assert rapor["monthly_projected_savings_tl"] == pytest.approx(
        rapor["daily_cost_saved_tl"] * 30, abs=0.05
    )

    print(
        f"\n[Günlük 14B] Yolcu: {rapor['total_predicted_passengers']} | "
        f"Midibüs: {rapor['midibus_offpeak_hours']} saat | "
        f"Ek Sefer: +{rapor['extra_peak_trips_added']} | "
        f"Aylık Tasarruf: {rapor['monthly_projected_savings_tl']:,.2f} TL"
    )

def test_optimize_route_hour_return_direction_alighting(optimizer: FleetOptimizer) -> None:
    res = optimizer.optimize_route_hour(
        hat_id="14B",
        yon="donus",
        saat=17,
        haftanin_gunu=1,
        ay=11,
        universite_durumu="normal",
        resmi_tatil=0,
        sicaklik_c=5.0,
        yagis_orani=0.2,
        include_shap=False,
    )

    ordered_stops = optimizer.get_ordered_stops("14B", "donus")
    assert [s["durak_id"] for s in res.stop_breakdown] == ordered_stops[:-1]
    assert sum(s["predicted_boarding"] for s in res.stop_breakdown) == res.total_boarding_demand
    # Dönüş yönünde ilk duraktan sonra ara iniş (%16) gerçekleşmeli
    assert res.stop_breakdown[0]["estimated_alighting"] == 0
    assert any(s["estimated_alighting"] > 0 for s in res.stop_breakdown[1:])


def test_weekend_and_holiday_headway_schedule(optimizer: FleetOptimizer) -> None:
    # 14B hafta sonu tarifesi: 15 dk aralık -> saatte 4 temel sefer
    res_weekend = optimizer.optimize_route_hour(
        hat_id="14B",
        yon="gidis",
        saat=11,
        haftanin_gunu=6,  # Pazar
        ay=11,
        universite_durumu="normal",
        resmi_tatil=0,
        include_shap=False,
    )
    assert res_weekend.baseline_trips == round(60 / ROUTE_CONFIGS["14B"]["headway_weekend_min"])

    # Hafta içi bile olsa resmi_tatil=1 olduğunda hafta sonu tarifesi uygulanmalı
    res_holiday = optimizer.optimize_route_hour(
        hat_id="14B",
        yon="gidis",
        saat=11,
        haftanin_gunu=2,  # Çarşamba
        ay=11,
        universite_durumu="normal",
        resmi_tatil=1,
        include_shap=False,
    )
    assert res_holiday.baseline_trips == res_weekend.baseline_trips
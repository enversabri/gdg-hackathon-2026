import numpy as np
import pandas as pd
import pytest

from hackathon.ai.drift import DriftGuard, DriftStatus


def _make_records(
    dates: list[str],
    durak_id: str,
    actual_values: list[int],
) -> pd.DataFrame:
    rows = []
    for dt_str, val in zip(dates, actual_values):
        rows.append(
            {
                "tarih": dt_str,
                "durak_id": durak_id,
                "hat_id": "14B",
                "yon": "gidis",
                "universite_durumu": "normal",
                "saat": 8,
                "haftanin_gunu": 0,
                "ay": 12,
                "resmi_tatil": 0,
                "sicaklik_c": -2.0,
                "yagis_orani": 0.1,
                "yolcu_sayisi": val,
            }
        )
    return pd.DataFrame(rows)


def test_normal_regime_does_not_trigger_update() -> None:
    guard = DriftGuard(mae_threshold=3.5, min_persistence_days=2, baseline_mae=2.2)
    df = _make_records(
        dates=["2026-12-10"] * 6,
        durak_id="D08",
        actual_values=[24, 26, 23, 25, 27, 24],
    )
    preds = [25, 25, 25, 25, 25, 25]  # MAE = 1.17

    result, clean_df = guard.evaluate(df, preds)

    assert result.status == DriftStatus.NORMAL
    assert result.should_update is False
    assert result.consecutive_drift_days == 0
    assert clean_df.empty


def test_single_day_concert_spike_blocked_as_transient_anomaly() -> None:
    guard = DriftGuard(mae_threshold=3.5, min_persistence_days=2, baseline_mae=2.2)

    # Tek günlük konser/maç sıçraması (tüm kayıtlar aynı tarihte)
    concert_df = _make_records(
        dates=["2026-12-12"] * 8,
        durak_id="D08",
        actual_values=[45, 48, 42, 46, 50, 44, 47, 49],
    )
    preds = [22] * 8  # MAE = 24.38, ancak tek gün!

    res_day1, clean_day1 = guard.evaluate(concert_df, preds)
    assert res_day1.status == DriftStatus.TRANSIENT_ANOMALY
    assert res_day1.should_update is False
    assert res_day1.elevated_days_count == 1
    assert res_day1.consecutive_drift_days == 1
    assert clean_day1.empty

    # Ertesi gün trafik normale dönerse sayaç sıfırlanmalı
    normal_df = _make_records(
        dates=["2026-12-13"] * 6,
        durak_id="D08",
        actual_values=[21, 23, 22, 24, 21, 22],
    )
    res_day2, _ = guard.evaluate(normal_df, [22] * 6)
    assert res_day2.status == DriftStatus.NORMAL
    assert res_day2.consecutive_drift_days == 0


def test_multi_day_kyk_dorm_shift_confirms_concept_drift_and_filters_outliers() -> None:
    guard = DriftGuard(mae_threshold=3.5, min_persistence_days=2, baseline_mae=2.2)

    # D05 yanına yeni KYK yurdu açıldı: 3 gün boyunca tutarlı +15 yolcu artışı + 1 adet bozuk sensör kaydı (95)
    dates = ["2026-12-14"] * 5 + ["2026-12-15"] * 5 + ["2026-12-16"] * 5
    actuals = [36, 38, 37, 35, 39] + [37, 36, 38, 37, 36] + [38, 37, 36, 39, 95]
    preds = [22] * 15

    df = _make_records(dates=dates, durak_id="D05", actual_values=actuals)
    result, clean_df = guard.evaluate(df, preds)

    assert result.status == DriftStatus.CONCEPT_DRIFT
    assert result.should_update is True
    assert result.elevated_days_count == 3
    assert result.directional_consistency == pytest.approx(1.0)
    assert result.affected_stops[0]["durak_id"] == "D05"
    # 95 yolcu yazan tekil sensör hatası temizlenmiş olmalı
    assert result.filtered_outlier_records == 1
    assert len(clean_df) == 14
    assert 95 not in clean_df["yolcu_sayisi"].tolist()

    print(f"\n[DriftGuard] {result.reason}")
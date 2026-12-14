"""
Talep Tahmin Motoru (`Predictor`) Birim ve Entegrasyon Testleri.

Çalıştırma:
    pytest tests/test_predict.py
    pytest tests/test_predict.py -s   # Gerçek vs. Tahmin tablosunu terminalde görmek için
"""
import numpy as np
import pandas as pd
import pytest

from hackathon.ai.constants import DEFAULT_CSV_PATH, FEATURES, MODEL_PATH, TARGET
from hackathon.ai.predict import Predictor


# ==============================================================================
# TEST FİKSTÜRLERİ (FIXTURES)
# ==============================================================================
@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """Eğitilmiş aktif modeli yükler; model dosyası yoksa testi atlar."""
    if not MODEL_PATH.exists():
        pytest.skip(f"Model dosyası bulunamadı ({MODEL_PATH}). Önce train.py çalıştırın.")
    return Predictor()


# ==============================================================================
# BİRİM VE ENTEGRASYON TESTLERİ
# ==============================================================================
def test_predictor_metadata_and_version(predictor: Predictor) -> None:
    """Model versiyonu, özellik listesi ve kategori şemasının eksiksiz yüklendiğini doğrular."""
    assert predictor.version >= 1
    assert predictor.features == FEATURES
    assert len(predictor.cat_cols) > 0
    assert len(predictor.num_cols) > 0


def test_predict_single_and_day(predictor: Predictor) -> None:
    """Tekli ve gün boyu (07:00-22:00) tahminlerin tutarlılığını ve saha mantığını doğrular."""
    tekli = predictor.predict_single(
        durak_id="D08",
        hat_id="14B",
        yon="gidis",
        universite_durumu="normal",
        saat=8,
        haftanin_gunu=0,
        ay=12,
        resmi_tatil=0,
        sicaklik_c=-2.5,
        yagis_orani=0.4,
    )
    assert isinstance(tekli, int)
    assert tekli >= 0

    gunluk = predictor.predict_day(
        durak_id="D08",
        hat_id="14B",
        yon="gidis",
        universite_durumu="normal",
        haftanin_gunu=0,
        ay=12,
        resmi_tatil=0,
        sicaklik_c=-2.5,
        yagis_orani=0.4,
        start_hour=7,
        end_hour=22,
    )
    assert len(gunluk) == 16
    assert all(item["tahmini_yolcu"] >= 0 for item in gunluk)

    # Sabah 08:00 pik talebi gece 22:00 talebinden yüksek olmalı
    saat_08 = next(x["tahmini_yolcu"] for x in gunluk if x["saat"] == 8)
    saat_22 = next(x["tahmini_yolcu"] for x in gunluk if x["saat"] == 22)
    assert saat_08 > saat_22


def test_predict_batch_on_dataset_sample(predictor: Predictor) -> None:
    """Veri setinden rastgele seçilen 10 kayıtta toplu tahmin ve hata sınırını doğrular."""
    if not DEFAULT_CSV_PATH.exists():
        pytest.skip(f"Veri seti bulunamadı: {DEFAULT_CSV_PATH}")

    df = pd.read_csv(DEFAULT_CSV_PATH)
    ornekler = df.sample(10, random_state=42).reset_index(drop=True)
    tahminler = predictor.predict_batch(ornekler.to_dict(orient="records"))

    assert len(tahminler) == 10
    assert all(isinstance(p, int) and p >= 0 for p in tahminler)

    gercekler = ornekler[TARGET].to_numpy(dtype=float)
    sample_mae = float(np.mean(np.abs(gercekler - np.array(tahminler, dtype=float))))
    assert sample_mae < 6.0

    print(f"\nAktif Model Versiyonu: v{predictor.version} (Örneklem MAE: ±{sample_mae:.2f} yolcu)")
    for row, pred in zip(ornekler.itertuples(), tahminler):
        gercek = int(getattr(row, TARGET))
        print(
            f"  {row.tarih} {row.saat:02d}:00 | {row.hat_id} {row.durak_id} "
            f"({row.yon:<5}) -> Gerçek: {gercek:>2}, Tahmin: {pred:>2}, Fark: {pred - gercek:+d}"
        )


def test_predict_missing_column_raises_error(predictor: Predictor) -> None:
    """Eksik özellik sütunu gönderildiğinde ValueError fırlatıldığını doğrular."""
    with pytest.raises(ValueError, match="eksik sütunlar"):
        predictor.predict_batch([{"durak_id": "D08", "saat": 8}])
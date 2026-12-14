"""
TreeSHAP Açıklanabilirlik Modülü (`DemandExplainer`) Birim ve Entegrasyon Testleri.

Çalıştırma:
    pytest tests/test_explainer.py -v
    pytest tests/test_explainer.py -v -s   # Detaylı SHAP raporunu terminalde görmek için
"""
import pandas as pd
import pytest
from hackathon.ai.constants import DEFAULT_CSV_PATH, MODEL_PATH
from hackathon.ai.explainer import DemandExplainer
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


@pytest.fixture(scope="module")
def explainer(predictor: Predictor) -> DemandExplainer:
    """Predictor nesnesine bağlı DemandExplainer örneği döndürür."""
    return DemandExplainer(predictor)


@pytest.fixture
def sample_scenario() -> dict:
    """Erzincan kış sabahı (08:00, -6°C, yağışlı) Dörtyol -> Kampüs senaryosu."""
    return {
        "durak_id": "D08",
        "hat_id": "14B",
        "yon": "gidis",
        "universite_durumu": "normal",
        "saat": 8,
        "haftanin_gunu": 0,
        "ay": 12,
        "resmi_tatil": 0,
        "sicaklik_c": -6.0,
        "yagis_orani": 0.65,
    }


# ==============================================================================
# BİRİM VE ENTEGRASYON TESTLERİ
# ==============================================================================
def test_format_feature_value_turkish_labels() -> None:
    """Ham özellik değerlerinin Türkçe okunabilir etiketlere doğru çevrildiğini doğrular."""
    assert DemandExplainer._format_feature_value("saat", 8) == "08:00"
    assert DemandExplainer._format_feature_value("haftanin_gunu", 0) == "Pazartesi"
    assert DemandExplainer._format_feature_value("ay", 12) == "Aralık"
    assert DemandExplainer._format_feature_value("yon", "gidis") == "Kampüse Gidiş"
    assert DemandExplainer._format_feature_value("yon", "donus") == "Merkeze Dönüş"
    assert DemandExplainer._format_feature_value("universite_durumu", "sinav") == "Sınav Haftası"
    assert DemandExplainer._format_feature_value("resmi_tatil", 1) == "Evet"
    assert DemandExplainer._format_feature_value("sicaklik_c", -6.0) == "-6.0°C"
    assert DemandExplainer._format_feature_value("yagis_orani", 0.65) == "%65"


def test_explain_record_structure_and_additivity(
    predictor: Predictor, explainer: DemandExplainer, sample_scenario: dict
) -> None:
    """
    Tekil senaryo açıklamasının veri yapısını, sıralamasını ve SHAP'ın
    temel toplamsallık (base_value + sum(shap) == raw_prediction) kuralını test eder.
    """
    result = explainer.explain_record(sample_scenario, top_k=6)

    assert result["model_version"] == predictor.version
    assert isinstance(result["predicted_passengers"], int)
    assert result["predicted_passengers"] >= 0
    assert len(result["top_reasons"]) == 6
    assert len(result["contributions"]) == len(predictor.features)

    # Katkılar mutlak etkiye göre büyükten küçüğe sıralı olmalı
    abs_impacts = [item["abs_impact"] for item in result["contributions"]]
    assert abs_impacts == sorted(abs_impacts, reverse=True)

    # SHAP toplamsallık garantisi (yuvarlama toleransı ±0.05)
    total_shap = sum(item["shap_value"] for item in result["contributions"])
    reconstructed = result["base_value"] + total_shap
    assert reconstructed == pytest.approx(result["raw_prediction"], abs=0.05)

    # `-s` bayrağıyla çalıştırıldığında özet raporu yazdır
    print(f"\n[SHAP v{result['model_version']}] Baz: {result['base_value']} -> Tahmin: {result['predicted_passengers']}")
    for reason in result["top_reasons"]:
        print(f"  • {reason}")


def test_global_importance_ranking(
    predictor: Predictor, explainer: DemandExplainer
) -> None:
    """1.000 kayıtlık örneklem üzerinde küresel özellik önem sıralamasını doğrular."""
    if not DEFAULT_CSV_PATH.exists():
        pytest.skip(f"Veri seti bulunamadı: {DEFAULT_CSV_PATH}")

    sample_df = pd.read_csv(DEFAULT_CSV_PATH).sample(1000, random_state=42)
    ranking = explainer.global_importance(sample_df)

    assert len(ranking) == len(predictor.features)

    # Ortalama |SHAP| değerleri azalan sırada olmalı
    scores = [item["mean_abs_shap"] for item in ranking]
    assert scores == sorted(scores, reverse=True)
    assert all(score >= 0 for score in scores)

    # Yüzdelik önem toplamı %100 civarında olmalı
    total_pct = sum(item["importance_pct"] for item in ranking)
    assert 99.5 <= total_pct <= 100.5
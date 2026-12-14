"""
TreeSHAP Tabanlı Karar Açıklama Modülü (Explainable AI — XAI).

XGBoost'un yerel C++ TreeSHAP motorunu (`pred_contribs=True`) kullanarak:
1. Kategorik değişkenlerle (`enable_categorical=True`) sıfır dönüşüm hatasıyla çalışır.
2. Sürekli öğrenme (`v1 -> v2 -> v3...`) sonrası güncellenen yeni karar ağaçlarını
   anında kapsar.
3. Her bir özelliğin (durak, saat, üniversite durumu, sıcaklık, yağış vb.) tahmine
   kaç yolcu (+ veya -) etki ettiğini Türkçe gerekçelerle raporlar.

Terminalden test: python -m src.ai.explainer
"""
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from .constants import DEFAULT_CSV_PATH

# ==============================================================================
# İNSAN OKUNABİLİR ÖZELLİK ETİKETLERİ
# ==============================================================================
FEATURE_LABELS: dict[str, str] = {
    "durak_id": "Durak Konumu",
    "hat_id": "Otobüs Hattı",
    "yon": "Sefer Yönü",
    "universite_durumu": "Üniversite Takvimi",
    "saat": "Saat Dilimi",
    "haftanin_gunu": "Haftanın Günü",
    "ay": "Ay / Mevsim",
    "resmi_tatil": "Resmi Tatil",
    "sicaklik_c": "Hava Sıcaklığı",
    "yagis_orani": "Yağış Oranı",
}

GUN_ADLARI = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AY_ADLARI = {
    1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan",
    5: "Mayıs", 6: "Haziran", 7: "Temmuz", 8: "Ağustos",
    9: "Eylül", 10: "Ekim", 11: "Kasım", 12: "Aralık",
}


def format_feature_value(feature: str, value: Any) -> str:
    """Ham özellik değerini Türkçe okunabilir biçime dönüştürür."""
    if feature == "saat":
        return f"{int(value):02d}:00"
    if feature == "haftanin_gunu":
        idx = int(value)
        return GUN_ADLARI[idx] if 0 <= idx < 7 else str(value)
    if feature == "ay":
        return AY_ADLARI.get(int(value), str(value))
    if feature == "yon":
        return "Kampüse Gidiş" if str(value) == "gidis" else "Merkeze Dönüş"
    if feature == "universite_durumu":
        return {
            "normal": "Normal Eğitim",
            "sinav": "Sınav Haftası",
            "tatil": "Akademik Tatil",
        }.get(str(value), str(value))
    if feature == "resmi_tatil":
        return "Evet" if int(value) == 1 else "Hayır"
    if feature == "sicaklik_c":
        return f"{float(value):.1f}°C"
    if feature == "yagis_orani":
        return f"%{int(round(float(value) * 100))}"
    return str(value)


# ==============================================================================
# TREESHAP AÇIKLAYICI SINIFI
# ==============================================================================
class DemandExplainer:
    """
    Eğitilmiş veya artımlı olarak güncellenmiş `Predictor` nesnesi üzerinde
    yerel (tekil tahmin) ve küresel (genel önem) SHAP analizi yapar.
    """

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor

    def explain_record(self, record: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        """
        Tek bir senaryo için her özelliğin tahmine yaptığı yolcu katkısını (SHAP) hesaplar.

        Matematiksel Garanti:
            base_value + sum(shap_values) == raw_prediction
        """
        X = self.predictor._prepare_dataframe([record])
        dmat = xgb.DMatrix(X, enable_categorical=True)

        # XGBoost yerel TreeSHAP çıktısı: son sütun baz değer (expected value), öncekiler SHAP
        contribs = self.predictor.model.get_booster().predict(dmat, pred_contribs=True)[0]
        base_value = float(contribs[-1])
        shap_vals = contribs[:-1]

        raw_pred = float(base_value + np.sum(shap_vals))
        final_pred = int(round(max(0.0, raw_pred)))

        contributions: list[dict[str, Any]] = []
        for feat, val in zip(self.predictor.features, shap_vals):
            raw_val = record[feat]
            shap_float = float(val)
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": raw_val,
                    "display_value": format_feature_value(feat, raw_val),
                    "shap_value": round(shap_float, 2),
                    "abs_impact": round(abs(shap_float), 2),
                    "direction": "artirici" if shap_float >= 0 else "azaltici",
                }
            )

        # En yüksek mutlak etkiye sahip özellikten başlayarak sırala
        contributions.sort(key=lambda item: item["abs_impact"], reverse=True)

        # En önemli etkenler için Türkçe özet cümleler oluştur
        reasons = [
            f"{c['label']} ({c['display_value']}): {c['shap_value']:+.2f} yolcu"
            for c in contributions[:top_k]
        ]

        return {
            "model_version": self.predictor.version,
            "base_value": round(base_value, 2),
            "raw_prediction": round(raw_pred, 2),
            "predicted_passengers": final_pred,
            "contributions": contributions,
            "top_reasons": reasons,
        }

    def global_importance(
        self, records: list[dict[str, Any]] | pd.DataFrame
    ) -> list[dict[str, Any]]:
        """
        Verilen örneklem üzerinde ortalama mutlak SHAP (Mean |SHAP|) değerlerini
        hesaplayarak modelin karar verirken en çok hangi özelliklere dayandığını çıkarır.
        """
        df_records = (
            records.to_dict(orient="records")
            if isinstance(records, pd.DataFrame)
            else records
        )
        X = self.predictor._prepare_dataframe(df_records)
        dmat = xgb.DMatrix(X, enable_categorical=True)

        contribs = self.predictor.model.get_booster().predict(dmat, pred_contribs=True)
        shap_matrix = contribs[:, :-1]
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        total_imp = float(np.sum(mean_abs)) or 1.0

        ranking = []
        for feat, score in zip(self.predictor.features, mean_abs):
            ranking.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "mean_abs_shap": round(float(score), 2),
                    "importance_pct": round(float(score) / total_imp * 100, 1),
                }
            )

        ranking.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        return ranking


# ==============================================================================
# TERMİNALDEN HIZLI SHAP TESTİ
# ==============================================================================
if __name__ == "__main__":
    from .predict import Predictor

    ai = Predictor()
    explainer = DemandExplainer(ai)

    ornek_senaryo = {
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

    aciklama = explainer.explain_record(ornek_senaryo, top_k=6)
    print("=" * 72)
    print(f"SHAP KARAR AÇIKLAMASI (Aktif Model: v{aciklama['model_version']})")
    print("=" * 72)
    print(f"Baz Beklenti (Ortalama Talep) : {aciklama['base_value']} yolcu")
    print(f"Nihai Tahmin                  : {aciklama['predicted_passengers']} yolcu\n")
    print("Tahmini Şekillendiren Başlıca Etkenler:")
    for neden in aciklama["top_reasons"]:
        print(f"  • {neden}")

    if DEFAULT_CSV_PATH.exists():
        sample_df = pd.read_csv(DEFAULT_CSV_PATH).sample(1000, random_state=42)
        global_imp = explainer.global_importance(sample_df)
        print("\nGenel Özellik Önem Sıralaması (1.000 Kayıt Ortalama |SHAP|):")
        for item in global_imp:
            print(
                f"  • {item['label']:<20} ({item['feature']:<17}): "
                f"±{item['mean_abs_shap']:.2f} yolcu (%{item['importance_pct']})"
            )
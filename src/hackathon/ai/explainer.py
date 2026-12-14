"""
TreeSHAP Tabanlı Karar Açıklama Modülü (Explainable AI — XAI).

XGBoost'un yerel C++ TreeSHAP motorunu (`pred_contribs=True`) kullanarak:
1. Kategorik değişkenlerle (`enable_categorical=True`) sıfır dönüşüm hatasıyla çalışır.
2. Sürekli öğrenme (`v1 -> v2 -> v3...`) sonrası güncellenen yeni karar ağaçlarını
   anında kapsar.
3. Her bir özelliğin (durak, saat, üniversite durumu, sıcaklık, yağış vb.) tahmine
   kaç yolcu (+ veya -) etki ettiğini Türkçe gerekçelerle raporlar.
"""
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from .constants import GUN_ADLARI, AY_ADLARI, FEATURE_LABELS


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

    def _predict_contribs(self, dmat: xgb.DMatrix) -> np.ndarray:
        """v1 early_stopping ve v2+ incremental ağaç aralıklarını senkronize ederek SHAP döndürür."""
        booster = self.predictor.model.get_booster()
        best_iter = booster.attr("best_iteration")
        iter_range = (0, int(best_iter) + 1) if best_iter is not None else (0, 0)
        return booster.predict(dmat, pred_contribs=True, iteration_range=iter_range)

    def explain_record(self, record: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        """
        Tek bir senaryo için her özelliğin tahmine yaptığı yolcu katkısını (SHAP) hesaplar.

        Matematiksel Garanti:
            base_value + sum(shap_values) == raw_prediction
        """
        X = self.predictor._prepare_dataframe([record])
        dmat = xgb.DMatrix(X, enable_categorical=True)

        # XGBoost yerel TreeSHAP çıktısı: son sütun baz değer (expected value), öncekiler SHAP
        contribs = self._predict_contribs(dmat)[0]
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
                    "display_value": self._format_feature_value(feat, raw_val),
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

        contribs = self._predict_contribs(dmat)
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

    @staticmethod
    def _format_feature_value(feature: str, value: Any) -> str:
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
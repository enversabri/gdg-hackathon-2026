import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from .constants import META_PATH, MODEL_PATH, TARGET
from .drift import DriftGuard
from .train import incremental_learn


# ==============================================================================
# SÜREKLİ ÖĞRENEBİLEN TALEP TAHMİN MOTORU
# ==============================================================================
class Predictor:
    """
    Eğitilmiş XGBoost modelini bellekte tutar, gerçek zamanlı tahmin üretir ve
    sahadan gerçekleşen yolcu sayıları geldiğinde modeli sıcak (hot-reload) olarak
    güncelleyip kendini geliştirebilir.
    """

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        meta_path: str | Path = META_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.drift_guard = DriftGuard(meta_path=self.meta_path)
        self.reload()

    def reload(self) -> None:
        """Diskteki en güncel model versiyonunu ve metadata bilgilerini belleğe yükler."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {self.model_path}. Önce temel eğitimi (train_model) çalıştırın."
            )
        if not self.meta_path.exists():
            raise FileNotFoundError(
                f"Metadata dosyası bulunamadı: {self.meta_path}. Önce temel eğitimi (train_model) çalıştırın."
            )

        self.metadata: dict[str, Any] = json.loads(
            self.meta_path.read_text(encoding="utf-8")
        )
        self.version: int = int(self.metadata.get("version", 1))
        self.features: list[str] = self.metadata["features"]
        self.cat_cols: list[str] = self.metadata["cat_cols"]
        self.num_cols: list[str] = self.metadata["num_cols"]
        self.categories: dict[str, list[Any]] = self.metadata["categories"]

        self.model = xgb.XGBRegressor()
        self.model.load_model(self.model_path)

        # Model güncellendiğinde DriftGuard'ın baz MAE referansını da senkronize et
        base_mae = self.metadata.get("metrics", {}).get("mae")
        if base_mae is not None and hasattr(self, "drift_guard"):
            self.drift_guard.baseline_mae = float(base_mae)

    def reset_drift_guard(self) -> None:
        """Demo veya test sıfırlamalarında DriftGuard iç sayacını temizler."""
        self.drift_guard.reset_state()

    def _prepare_dataframe(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """
        Gelen kayıt listesini eğitimdeki sütun sırası ve kategori şemasıyla
        birebir uyumlu bir DataFrame'e dönüştürür.
        """
        if not records:
            raise ValueError("Tahmin için en az bir kayıt gönderilmelidir.")

        df = pd.DataFrame(records)
        missing_cols = set(self.features) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Tahmin girdisinde eksik sütunlar var: {missing_cols}")

        df = df[self.features].copy()

        for col in self.cat_cols:
            df[col] = pd.Categorical(
                df[col].astype(str),
                categories=[str(c) for c in self.categories[col]],
            )

        for col in self.num_cols:
            df[col] = pd.to_numeric(df[col], errors="raise")

        return df

    def predict_batch(self, records: list[dict[str, Any]]) -> list[int]:
        """Birden fazla senaryo veya kayıt için toplu yolcu tahmini döndürür."""
        X = self._prepare_dataframe(records)
        raw_preds = self.model.predict(X)
        clipped = np.clip(raw_preds, 0, None)
        return [int(round(float(val))) for val in clipped]

    def predict_single(
        self,
        durak_id: str,
        hat_id: str,
        yon: str,
        universite_durumu: str,
        saat: int,
        haftanin_gunu: int,
        ay: int,
        resmi_tatil: int,
        sicaklik_c: float,
        yagis_orani: float,
    ) -> int:
        """Tek bir durak, hat, saat ve senaryo için tahmini yolcu sayısını döndürür."""
        record = {
            "durak_id": durak_id,
            "hat_id": hat_id,
            "yon": yon,
            "universite_durumu": universite_durumu,
            "saat": saat,
            "haftanin_gunu": haftanin_gunu,
            "ay": ay,
            "resmi_tatil": resmi_tatil,
            "sicaklik_c": sicaklik_c,
            "yagis_orani": yagis_orani,
        }
        return self.predict_batch([record])[0]

    def predict_day(
        self,
        durak_id: str,
        hat_id: str,
        yon: str,
        universite_durumu: str,
        haftanin_gunu: int,
        ay: int,
        resmi_tatil: int,
        sicaklik_c: float,
        yagis_orani: float,
        start_hour: int = 7,
        end_hour: int = 22,
    ) -> list[dict[str, int]]:
        """Seçilen durak, hat ve gün koşulları için 07:00-22:00 saatlik tahmin üretir."""
        hours = list(range(start_hour, end_hour + 1))
        records = [
            {
                "durak_id": durak_id,
                "hat_id": hat_id,
                "yon": yon,
                "universite_durumu": universite_durumu,
                "saat": hour,
                "haftanin_gunu": haftanin_gunu,
                "ay": ay,
                "resmi_tatil": resmi_tatil,
                "sicaklik_c": sicaklik_c,
                "yagis_orani": yagis_orani,
            }
            for hour in hours
        ]
        preds = self.predict_batch(records)
        return [
            {"saat": hour, "tahmini_yolcu": pred}
            for hour, pred in zip(hours, preds)
        ]

    def explain_single(
        self,
        durak_id: str,
        hat_id: str,
        yon: str,
        universite_durumu: str,
        saat: int,
        haftanin_gunu: int,
        ay: int,
        resmi_tatil: int,
        sicaklik_c: float,
        yagis_orani: float,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Tek bir senaryo için tahminle birlikte özellik bazlı SHAP gerekçelerini döndürür."""
        from .explainer import DemandExplainer

        record = {
            "durak_id": durak_id,
            "hat_id": hat_id,
            "yon": yon,
            "universite_durumu": universite_durumu,
            "saat": saat,
            "haftanin_gunu": haftanin_gunu,
            "ay": ay,
            "resmi_tatil": resmi_tatil,
            "sicaklik_c": sicaklik_c,
            "yagis_orani": yagis_orani,
        }
        return DemandExplainer(self).explain_record(record, top_k=top_k)

    def observe_and_learn(
        self,
        observed_records: list[dict[str, Any]] | pd.DataFrame,
        auto_update_on_drift_only: bool = False,
    ) -> dict[str, Any]:
        """
        KAPALI DEVRE ÖĞRENME (CLOSED-LOOP LEARNING):
        Sahadan gelen gerçek biniş verilerini mevcut tahminlerle kıyaslar.
        Eğer `auto_update_on_drift_only=True` ise yalnızca hata eşiği (DRIFT_MAE_THRESHOLD)
        aşıldığında modeli günceller; False ise her yeni partide artımlı öğrenme yapar.
        Güncelleme sonrası bellekteki modeli otomatik yeniler (hot-reload).
        """
        df_obs = (
            observed_records.copy()
            if isinstance(observed_records, pd.DataFrame)
            else pd.DataFrame(observed_records)
        )
        preds = np.array(self.predict_batch(df_obs.to_dict(orient="records")), dtype=float)
        actuals = df_obs[TARGET].to_numpy(dtype=float)
        current_mae = float(np.mean(np.abs(actuals - preds)))

        threshold = self.drift_guard.mae_threshold  # modelin olağan hatasına göre ölçekli eşik
        if auto_update_on_drift_only and current_mae < threshold:
            return {
                "updated": False,
                "reason": f"Hata eşik altında (MAE={current_mae:.2f} < {threshold:.2f}), güncelleme gerekmedi.",
                "version": self.version,
                "observed_mae": round(current_mae, 2),
            }

        report = incremental_learn(df_obs)
        self.reload()
        return {
            "updated": True,
            **report,
        }

    def observe_with_guard(
        self,
        observed_records: list[dict[str, Any]] | pd.DataFrame,
        drift_guard: DriftGuard | None = None,
    ) -> dict[str, Any]:
        """
        Korumalı Kapalı Devre Öğrenme (Outlier-Safe Closed-Loop Learning):
        Kalıcı `self.drift_guard` durumu üzerinden ardışık gün/pencere takibi yapar;
        geçici anomalileri (maç/konser) reddeder, yalnızca doğrulanan kavram
        kaymasında (`CONCEPT_DRIFT`) temizlenmiş veriyle modeli günceller.
        """
        guard = drift_guard if drift_guard is not None else self.drift_guard
        df_obs = (
            observed_records.copy()
            if isinstance(observed_records, pd.DataFrame)
            else pd.DataFrame(observed_records)
        )
        preds = self.predict_batch(df_obs.to_dict(orient="records"))
        analysis, clean_df = guard.evaluate(df_obs, preds)

        if not analysis.should_update:
            return {
                "updated": False,
                "version": self.version,
                "drift_analysis": analysis.to_dict(),
            }

        report = incremental_learn(clean_df)
        self.reload()
        guard.reset_state()
        return {
            "updated": True,
            "drift_analysis": analysis.to_dict(),
            **report,
        }
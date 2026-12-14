"""
Anomali vs. Kavram Kayması Ayrıştırıcı (Outlier-Safe Drift Guard).

Sürekli öğrenen XGBoost modelinin:
1. Tek günlük maç, konser, miting veya hava olayı kaynaklı geçici sıçramaları
   (Transient Anomaly) kalıcı sanıp ağırlıklarını bozmasını engeller.
2. Çok günlük ve yönlü olarak tutarlı yapısal değişimleri (Concept Drift — örn.
   yeni KYK yurdu veya fakülte binası açılması) istatistiksel olarak doğrulayıp
   artımlı öğrenmeye (incremental_learn) onay verir.
3. Eğitim öncesi tekil sensör/validatör uç değerlerini (point outliers) ayıklar.
"""
from dataclasses import asdict, dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import DRIFT_MAE_THRESHOLD, META_PATH, TARGET


class DriftStatus(str, Enum):
    NORMAL = "NORMAL"
    TRANSIENT_ANOMALY = "TRANSIENT_ANOMALY"
    CONCEPT_DRIFT = "CONCEPT_DRIFT"


@dataclass
class DriftAnalysisResult:
    status: DriftStatus
    should_update: bool
    observed_mae: float
    signed_mean_error: float
    robust_z_score: float
    directional_consistency: float
    page_hinkley_stat: float
    elevated_days_count: int
    consecutive_drift_days: int
    affected_stops: list[dict[str, Any]]
    clean_training_records: int
    filtered_outlier_records: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


class DriftGuard:
    """
    Artık hatalar (residuals) üzerinde yönlü tutarlılık, Page-Hinkley değişim
    noktası istatistiği ve çok günlük süreklilik analizi yaparak geçici anomali
    ile kalıcı kavram kaymasını ayırır.
    """

    def __init__(
        self,
        mae_threshold: float = DRIFT_MAE_THRESHOLD,
        min_persistence_days: int = 2,
        min_directional_consistency: float = 0.60,
        baseline_mae: float | None = None,
        baseline_sigma: float = 2.60,
        outlier_mad_cutoff: float = 4.5,
        meta_path: str | Path = META_PATH,
    ) -> None:
        if min_persistence_days < 1:
            raise ValueError("min_persistence_days en az 1 olmalıdır.")

        self.min_persistence_days = int(min_persistence_days)
        self.min_directional_consistency = float(min_directional_consistency)
        self.baseline_sigma = max(1e-6, float(baseline_sigma))
        self.outlier_mad_cutoff = float(outlier_mad_cutoff)

        self.base_mae_threshold = float(mae_threshold)
        if baseline_mae is not None:
            self.baseline_mae = float(baseline_mae)
        else:
            self.baseline_mae = self._load_baseline_mae(Path(meta_path))

        self.consecutive_drift_days: int = 0
        self.page_hinkley_stat: float = 0.0
        self._last_drift_sign: int = 0

    # Eşik, modelin kendi olağan hatasına göre ölçeklenir: veri ölçeği büyüdükçe
    # (ör. saatte yüzlerce yolcu) sabit 3.5 yolcu eşiği her partiyi "sapma" sayardı.
    DRIFT_TO_BASELINE_RATIO = 1.5

    @property
    def baseline_mae(self) -> float:
        return self._baseline_mae

    @baseline_mae.setter
    def baseline_mae(self, value: float) -> None:
        self._baseline_mae = float(value)
        self.mae_threshold = max(self.base_mae_threshold, self.DRIFT_TO_BASELINE_RATIO * self._baseline_mae)

    @staticmethod
    def _load_baseline_mae(meta_path: Path) -> float:
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return float(meta.get("metrics", {}).get("mae", 2.30))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        return 2.30

    def reset_state(self) -> None:
        """Ardışık gün sayacını ve Page-Hinkley birikimini sıfırlar."""
        self.consecutive_drift_days = 0
        self.page_hinkley_stat = 0.0
        self._last_drift_sign = 0

    def _count_persistent_days(
        self,
        df: pd.DataFrame,
        residuals: np.ndarray,
    ) -> tuple[int, int]:
        """
        Veri setindeki günleri ('tarih' sütunu varsa gün bazında, yoksa tek pencere
        olarak) inceler ve eşik üstü yönlü kayma görülen gün sayısını döndürür.

        Returns:
            (elevated_days_in_batch, dominant_sign)
        """
        if "tarih" not in df.columns:
            mae = float(np.mean(np.abs(residuals)))
            dir_cons = float(np.abs(np.sum(residuals)) / (np.sum(np.abs(residuals)) + 1e-9))
            sign = 1 if np.sum(residuals) >= 0 else -1
            if mae >= self.mae_threshold and dir_cons >= self.min_directional_consistency:
                return 1, sign
            return 0, 0

        temp = pd.DataFrame({"tarih": df["tarih"].astype(str), "res": residuals})
        elevated_days = 0
        net_sign_sum = 0.0

        for _, grp in temp.groupby("tarih", sort=True):
            r = grp["res"].to_numpy(dtype=float)
            day_mae = float(np.mean(np.abs(r)))
            day_dir = float(np.abs(np.sum(r)) / (np.sum(np.abs(r)) + 1e-9))
            if day_mae >= self.mae_threshold and day_dir >= self.min_directional_consistency:
                elevated_days += 1
                net_sign_sum += float(np.sum(r))

        dominant_sign = 1 if net_sign_sum >= 0 else -1
        return elevated_days, dominant_sign

    def _detect_stop_hotspots(
        self,
        df: pd.DataFrame,
        residuals: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Hangi duraklarda en az 3 gözlemle eşik üstü sistematik sapma oluştuğunu çıkarır."""
        if "durak_id" not in df.columns:
            return []

        temp = pd.DataFrame({"durak_id": df["durak_id"].astype(str), "res": residuals})
        hotspots: list[dict[str, Any]] = []

        for durak_id, grp in temp.groupby("durak_id"):
            r = grp["res"].to_numpy(dtype=float)
            stop_mae = float(np.mean(np.abs(r)))
            stop_bias = float(np.mean(r))
            if stop_mae >= self.mae_threshold and len(r) >= 3:
                hotspots.append(
                    {
                        "durak_id": durak_id,
                        "sample_count": int(len(r)),
                        "mae": round(stop_mae, 2),
                        "mean_shift": round(stop_bias, 2),
                    }
                )

        hotspots.sort(key=lambda item: item["mae"], reverse=True)
        return hotspots

    def filter_extreme_outliers(
        self,
        df: pd.DataFrame,
        residuals: np.ndarray,
    ) -> tuple[pd.DataFrame, int]:
        """
        Kalıcı kayma onaylandığında bile eğitim setini bozabilecek aşırı tekil
        sensör/validatör hatalarını MAD (Median Absolute Deviation) ile ayıklar.
        """
        if len(df) < 5:
            return df.copy(), 0

        med = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - med)))
        robust_scale = max(1.4826 * mad, self.baseline_sigma)
        z_scores = np.abs(residuals - med) / robust_scale

        inlier_mask = z_scores <= self.outlier_mad_cutoff
        if not np.any(inlier_mask):
            return df.copy(), 0

        filtered_count = int(np.sum(~inlier_mask))
        return df.loc[inlier_mask].reset_index(drop=True), filtered_count

    def evaluate(
        self,
        observed_df: pd.DataFrame,
        predictions: list[int] | np.ndarray,
    ) -> tuple[DriftAnalysisResult, pd.DataFrame]:
        """
        Gerçekleşen gözlemler ile model tahminlerini kıyaslayarak durum kararı
        üretir ve eğitim için temizlenmiş DataFrame'i döndürür.
        """
        if observed_df.empty:
            raise ValueError("Drift analizi için en az 1 gözlem kaydı gereklidir.")
        if TARGET not in observed_df.columns:
            raise ValueError(f"Gözlem verisinde '{TARGET}' hedef sütunu bulunamadı.")

        actuals = pd.to_numeric(observed_df[TARGET], errors="raise").to_numpy(dtype=float)
        preds = np.asarray(predictions, dtype=float)
        if len(actuals) != len(preds):
            raise ValueError("Gözlem sayısı ile tahmin sayısı eşleşmiyor.")

        residuals = actuals - preds
        abs_errors = np.abs(residuals)

        observed_mae = float(np.mean(abs_errors))
        signed_mean_error = float(np.mean(residuals))
        robust_z = (observed_mae - self.baseline_mae) / self.baseline_sigma
        dir_consistency = float(
            np.abs(np.sum(residuals)) / (np.sum(abs_errors) + 1e-9)
        )

        hotspots = self._detect_stop_hotspots(observed_df, residuals)
        batch_elevated_days, dominant_sign = self._count_persistent_days(
            observed_df, residuals
        )
        if batch_elevated_days == 0:
            ref_shift = hotspots[0]["mean_shift"] if hotspots else signed_mean_error
            dominant_sign = 1 if ref_shift >= 0 else -1

        # Page-Hinkley değişim noktası güncellemesi
        effective_mae = (
            max(observed_mae, hotspots[0]["mae"]) if hotspots else observed_mae
        )
        excess_error = effective_mae - self.mae_threshold
        if excess_error > 0:
            self.page_hinkley_stat = round(self.page_hinkley_stat + excess_error, 3)
        else:
            self.page_hinkley_stat = round(max(0.0, self.page_hinkley_stat * 0.5), 3)

        # 1. DURUM: NORMAL REJİM
        is_elevated = observed_mae >= self.mae_threshold or len(hotspots) > 0
        is_directional = dir_consistency >= self.min_directional_consistency

        if not is_elevated or not is_directional:
            self.consecutive_drift_days = 0
            self._last_drift_sign = 0
            reason = (
                f"NORMAL REJİM: Gözlenen MAE={observed_mae:.2f} yolcu "
                f"(eşik={self.mae_threshold:.2f}, yön tutarlılığı=%{dir_consistency * 100:.0f}). "
                f"Model güncel, ek eğitime gerek yok."
            )
            result = DriftAnalysisResult(
                status=DriftStatus.NORMAL,
                should_update=False,
                observed_mae=round(observed_mae, 2),
                signed_mean_error=round(signed_mean_error, 2),
                robust_z_score=round(robust_z, 2),
                directional_consistency=round(dir_consistency, 3),
                page_hinkley_stat=self.page_hinkley_stat,
                elevated_days_count=0,
                consecutive_drift_days=0,
                affected_stops=hotspots,
                clean_training_records=0,
                filtered_outlier_records=0,
                reason=reason,
            )
            return result, observed_df.iloc[0:0].copy()

        # Yön değiştiyse (ör. önce + kayma sonra - kayma) sayacı yeni yönden başlat
        if self._last_drift_sign != 0 and dominant_sign != self._last_drift_sign:
            self.consecutive_drift_days = 0

        self._last_drift_sign = dominant_sign
        increment_days = max(1, batch_elevated_days)
        self.consecutive_drift_days += increment_days
        effective_persistence = max(batch_elevated_days, self.consecutive_drift_days)

        # 2. DURUM: GEÇİCİ ANOMALİ (Tek günlük maç / konser / etkinlik sıçraması)
        if effective_persistence < self.min_persistence_days:
            reason = (
                f"GEÇİCİ ANOMALİ ENGELLENDİ: MAE={observed_mae:.2f} yolcu ve yön tutarlılığı "
                f"%{dir_consistency * 100:.0f} yüksek; ancak sapma yalnızca {effective_persistence} gün "
                f"görüldü (gerekli süreklilik: >={self.min_persistence_days} gün). "
                f"Tek günlük maç/konser sıçramasına aşırı uyumu (overfitting) önlemek için eğitim durduruldu."
            )
            result = DriftAnalysisResult(
                status=DriftStatus.TRANSIENT_ANOMALY,
                should_update=False,
                observed_mae=round(observed_mae, 2),
                signed_mean_error=round(signed_mean_error, 2),
                robust_z_score=round(robust_z, 2),
                directional_consistency=round(dir_consistency, 3),
                page_hinkley_stat=self.page_hinkley_stat,
                elevated_days_count=batch_elevated_days,
                consecutive_drift_days=self.consecutive_drift_days,
                affected_stops=hotspots,
                clean_training_records=0,
                filtered_outlier_records=0,
                reason=reason,
            )
            return result, observed_df.iloc[0:0].copy()

        # 3. DURUM: KALICI KAVRAM KAYMASI (Concept Drift Doğrulandı)
        clean_df, filtered_outliers = self.filter_extreme_outliers(observed_df, residuals)
        hotspot_text = (
            ", ".join(f"{h['durak_id']} ({h['mean_shift']:+.1f})" for h in hotspots[:3])
            if hotspots
            else "hat geneli"
        )
        reason = (
            f"KALICI KAVRAM KAYMASI DOĞRULANDI: {effective_persistence} gün boyunca tutarlı "
            f"sapma (MAE={observed_mae:.2f}, ortalama kayma={signed_mean_error:+.2f} yolcu, "
            f"odak: {hotspot_text}). Sürekli öğrenme onaylandı."
        )
        result = DriftAnalysisResult(
            status=DriftStatus.CONCEPT_DRIFT,
            should_update=True,
            observed_mae=round(observed_mae, 2),
            signed_mean_error=round(signed_mean_error, 2),
            robust_z_score=round(robust_z, 2),
            directional_consistency=round(dir_consistency, 3),
            page_hinkley_stat=self.page_hinkley_stat,
            elevated_days_count=batch_elevated_days,
            consecutive_drift_days=self.consecutive_drift_days,
            affected_stops=hotspots,
            clean_training_records=len(clean_df),
            filtered_outlier_records=filtered_outliers,
            reason=reason,
        )
        return result, clean_df
"""
API istek/yanıt şemaları (Pydantic v2).

Kategorik alanlar `Literal` ile sınırlandırılır; durak kimlikleri ise modelin
eğitimde gördüğü kategori listesiyle çalışma anında doğrulanır (bkz. app.py).
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

HatId = Literal["14A", "14B"]
Yon = Literal["gidis", "donus"]
UniversiteDurumu = Literal["normal", "sinav", "tatil"]
AracTipi = Literal["midibus", "standard"]
VarisProfili = Literal["surge", "uniform"]


# ==============================================================================
# ORTAK SENARYO ALANLARI
# ==============================================================================
class Scenario(BaseModel):
    """Hat + gün koşulları (durak ve saat hariç)."""

    model_config = ConfigDict(extra="forbid")

    hat_id: HatId = Field(examples=["14B"])
    yon: Yon = Field(examples=["gidis"])
    universite_durumu: UniversiteDurumu = "normal"
    haftanin_gunu: int = Field(ge=0, le=6, description="0=Pazartesi … 6=Pazar", examples=[0])
    ay: int = Field(ge=1, le=12, examples=[10])
    resmi_tatil: int = Field(0, ge=0, le=1)
    sicaklik_c: float = Field(10.0, ge=-40, le=50)
    yagis_orani: float = Field(0.0, ge=0, le=1, description="0.0 – 1.0 arası")


class DemandRecord(Scenario):
    """Tek bir durak + saat için tam özellik kaydı."""

    durak_id: str = Field(min_length=1, max_length=16, examples=["D01"])
    saat: int = Field(ge=0, le=23, examples=[8])


class ObservedRecord(DemandRecord):
    """Sahadan gelen gerçekleşmiş biniş kaydı (sürekli öğrenme girdisi)."""

    yolcu_sayisi: float = Field(ge=0, description="Gerçekleşen yolcu sayısı")
    tarih: str | None = Field(
        None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="YYYY-AA-GG. Gönderilirse DriftGuard gün bazında süreklilik analizi yapar.",
        examples=["2026-12-14"],
    )


# ==============================================================================
# TAHMİN
# ==============================================================================
class PredictResponse(BaseModel):
    model_version: int
    tahmini_yolcu: int


class BatchPredictRequest(BaseModel):
    records: list[DemandRecord] = Field(min_length=1)


class BatchPredictResponse(BaseModel):
    model_version: int
    predictions: list[int]


class DayPredictRequest(Scenario):
    durak_id: str = Field(min_length=1, max_length=16, examples=["D01"])
    start_hour: int = Field(7, ge=0, le=23)
    end_hour: int = Field(22, ge=0, le=23)


class HourlyPrediction(BaseModel):
    saat: int
    tahmini_yolcu: int


class DayPredictResponse(BaseModel):
    model_version: int
    durak_id: str
    hourly: list[HourlyPrediction]
    toplam_yolcu: int
    pik_saat: int


# ==============================================================================
# AÇIKLANABİLİRLİK (SHAP)
# ==============================================================================
class ExplainRequest(DemandRecord):
    top_k: int = Field(5, ge=1, le=10)


class GlobalImportanceRequest(BaseModel):
    records: list[DemandRecord] | None = Field(
        None,
        description="Boş bırakılırsa deneyim havuzundan (replay buffer) örneklem alınır.",
    )
    sample_size: int | None = Field(None, ge=10, le=10_000)


# ==============================================================================
# SÜREKLİ ÖĞRENME
# ==============================================================================
class ObserveRequest(BaseModel):
    records: list[ObservedRecord] = Field(min_length=1)
    auto_update_on_drift_only: bool = Field(
        False,
        description="True ise yalnızca MAE eşiği aşıldığında model güncellenir.",
    )


class GuardedObserveRequest(BaseModel):
    records: list[ObservedRecord] = Field(min_length=1)


class IncrementalLearnRequest(BaseModel):
    records: list[ObservedRecord] = Field(min_length=1)
    replay_sample_size: int = Field(1000, ge=0, le=10_000)
    new_data_weight: float | None = Field(None, gt=0, le=100)
    n_new_trees: int | None = Field(None, ge=1, le=1000)
    learning_rate: float | None = Field(None, gt=0, le=1)


# ==============================================================================
# FİLO OPTİMİZASYONU & DİNAMİK ÇİZELGE
# ==============================================================================
class OptimizeHourRequest(Scenario):
    saat: int = Field(ge=0, le=23, examples=[8])
    include_shap: bool = True


class OptimizeDayRequest(Scenario):
    start_hour: int = Field(7, ge=0, le=23)
    end_hour: int = Field(22, ge=0, le=23)


class ScheduleHourRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hat_id: HatId
    yon: Yon
    saat: int = Field(ge=0, le=23)
    num_trips: int = Field(ge=1, le=60)
    corridor_peak_demand: float = Field(ge=0)
    vehicle_type: AracTipi = "standard"
    arrival_profile: VarisProfili | None = None
    peak_minute: float = Field(18.0, ge=0, le=60)


class ScheduleFromScenarioRequest(OptimizeHourRequest):
    arrival_profile: VarisProfili | None = None
    peak_minute: float = Field(18.0, ge=0, le=60)


class OccupancyRequest(Scenario):
    saat: int = Field(ge=0, le=23, examples=[8])
    peak_minute: float = Field(18.0, ge=0, le=60)


class ScheduleFromScenarioResponse(BaseModel):
    optimization: dict[str, Any]
    schedule: dict[str, Any]


# ==============================================================================
# GENEL
# ==============================================================================
class MessageResponse(BaseModel):
    ok: bool = True
    message: str
    data: dict[str, Any] | None = None


# ==============================================================================
# YÖNETİCİ GİRİŞİ
# ==============================================================================
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: int
    auth_enabled: bool


# ==============================================================================
# FİLO (ARAÇ KAYITLARI)
# ==============================================================================
AracDurumu = Literal["seferde", "beklemede", "bakimda"]


def _normalize_plate(value: str) -> str:
    raw = re.sub(r"\s+", "", value.strip().upper())
    m = re.fullmatch(r"(\d{2})([A-Z]{1,3})(\d{2,4})", raw)
    if not m:
        raise ValueError("Plaka biçimi geçersiz. Örnek: 24 ABC 101")
    return " ".join(m.groups())


class VehicleBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hat_id: HatId
    arac_tipi: AracTipi
    durum: AracDurumu = "beklemede"
    surucu: str | None = Field(None, max_length=80)
    model_yili: int | None = Field(None, ge=1980, le=2035)
    kilometre: int | None = Field(None, ge=0, le=5_000_000)
    yakit_pct: int | None = Field(None, ge=0, le=100)
    sonraki_bakim: dt.date | None = None


class VehicleCreate(VehicleBase):
    plaka: str = Field(min_length=5, max_length=16, examples=["24 ABC 101"])

    @field_validator("plaka")
    @classmethod
    def _plate(cls, v: str) -> str:
        return _normalize_plate(v)


class VehicleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plaka: str | None = Field(None, min_length=5, max_length=16)
    hat_id: HatId | None = None
    arac_tipi: AracTipi | None = None
    durum: AracDurumu | None = None
    surucu: str | None = Field(None, max_length=80)
    model_yili: int | None = Field(None, ge=1980, le=2035)
    kilometre: int | None = Field(None, ge=0, le=5_000_000)
    yakit_pct: int | None = Field(None, ge=0, le=100)
    sonraki_bakim: dt.date | None = None

    @field_validator("plaka")
    @classmethod
    def _plate(cls, v: str | None) -> str | None:
        return _normalize_plate(v) if v is not None else None


class Vehicle(VehicleBase):
    id: int
    plaka: str
    olusturma: str
    guncelleme: str


# ==============================================================================
# SAHA GÖZLEMLERİ
# ==============================================================================
class RecordObservationsRequest(BaseModel):
    records: list[ObservedRecord] = Field(min_length=1)

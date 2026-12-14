"""
Erzincan 14-A / 14-B Akıllı Ulaşım — FastAPI Servis Katmanı.

Katmanlar:
    src.hackathon.ai    -> XGBoost talep tahmini, TreeSHAP, sürekli öğrenme, DriftGuard
    src.hackathon.core  -> Filo/sefer optimizasyonu, dinamik kalkış çizelgesi
    src.hackathon.api   -> (bu dosya) HTTP uçları

Çalıştırma (proje kök dizininden; `models/` ve `data/` göreli yolları için önemli):
    uvicorn hackathon.api.app:app --reload
    # Swagger: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from hackathon.ai.constants import (
    DEFAULT_CSV_PATH,
    LEARNING_LOG_PATH,
    REPLAY_BUFFER_PATH,
    VERSIONS_DIR,
)
from hackathon.ai.explainer import DemandExplainer
from hackathon.ai.predict import Predictor
from hackathon.ai.train import incremental_learn, train_model
from hackathon.core.constants import (
    AVG_SPEED_KMH,
    BUS_SPECS,
    DIESEL_PRICE_TL,
    ROUTE_CONFIGS,
    SHELTERED_STOPS_APPROX,
    STOP_COORDS_APPROX,
    WALK_DETOUR_FACTOR,
    WALK_M_PER_MIN,
)
from hackathon.core.occupancy import build_occupancy
from hackathon.core.optimizer import FleetOptimizer
from hackathon.core.scheduler import DynamicHeadwayScheduler

from .config import settings
from .context import build_context, haversine_m, load_stops
from .db import Database, DuplicatePlate
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    DayPredictRequest,
    DayPredictResponse,
    DemandRecord,
    ExplainRequest,
    GlobalImportanceRequest,
    GuardedObserveRequest,
    IncrementalLearnRequest,
    LoginRequest,
    LoginResponse,
    MessageResponse,
    OccupancyRequest,
    ObserveRequest,
    OptimizeDayRequest,
    OptimizeHourRequest,
    PredictResponse,
    RecordObservationsRequest,
    ScheduleFromScenarioRequest,
    ScheduleFromScenarioResponse,
    ScheduleHourRequest,
    Vehicle,
    VehicleCreate,
    VehicleUpdate,
)


# ==============================================================================
# SERVİS DURUMU (Tekil model örneği + eşzamanlılık kilidi)
# ==============================================================================
class ServiceState:
    """
    Predictor / FleetOptimizer / DemandExplainer nesnelerini tek bir model
    örneği üzerinde paylaştırır. Sürekli öğrenme modeli diskte ve bellekte
    yerinde değiştirdiği için tüm model erişimleri tek bir RLock ile sıralanır.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.predictor: Predictor | None = None
        self.optimizer: FleetOptimizer | None = None
        self.explainer: DemandExplainer | None = None
        self.scheduler = DynamicHeadwayScheduler()
        self.load_error: str | None = None
        self.db: Database | None = None

    def open_db(self) -> None:
        self.db = Database(settings.db_path)

    def active_fleet(self, hat_id: str) -> int | None:
        """Otobüsler kaydındaki, bakımda olmayan araç sayısı (kayıt yoksa None -> varsayılan filo)."""
        if self.db is None:
            return None
        n = sum(1 for v in self.db.list_vehicles(hat_id=hat_id) if v["durum"] != "bakimda")
        return n or None

    def load(self) -> None:
        with self.lock:
            try:
                predictor = Predictor()
            except FileNotFoundError as exc:
                self.predictor = self.optimizer = self.explainer = None
                self.load_error = str(exc)
                return
            self.predictor = predictor
            self.optimizer = FleetOptimizer(predictor, fleet_provider=self.active_fleet)
            self.explainer = DemandExplainer(predictor)
            self.load_error = None

    @property
    def ready(self) -> bool:
        return self.predictor is not None


state = ServiceState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.open_db()
    state.load()
    yield


# ==============================================================================
# YARDIMCILAR & BAĞIMLILIKLAR
# ==============================================================================
def to_native(obj: Any) -> Any:
    """numpy / pandas tiplerini JSON'a uygun yerel Python tiplerine çevirir."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def get_predictor() -> Predictor:
    if state.predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model yüklü değil: {state.load_error}. Önce POST {settings.api_prefix}/model/train çağırın.",
        )
    return state.predictor


# Oturum jetonu imzalıdır (HMAC-SHA256) ve süresini kendi içinde taşır: sunucu
# yeniden başlasa (--reload) ya da birden fazla worker çalışsa da geçerli kalır.
# Çıkış yapılan jetonlar süreleri dolana kadar bellekteki listede tutulur.
_TOKEN_SECRET = hashlib.sha256(
    f"erzincan-rota:{settings.admin_username}:{settings.admin_password}".encode("utf-8")
).digest()
_revoked: dict[str, float] = {}
_tokens_lock = threading.Lock()


def _same(a: str, b: str) -> bool:
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _sign(payload: str) -> str:
    return hmac.new(_TOKEN_SECRET, payload.encode("ascii"), hashlib.sha256).hexdigest()


def _issue_token() -> tuple[str, int]:
    expires = int(time.time() + settings.token_ttl_minutes * 60)
    payload = f"{expires}.{secrets.token_hex(8)}"
    return f"{payload}.{_sign(payload)}", expires


def _token_valid(token: str) -> bool:
    try:
        exp_str, nonce, sig = token.split(".")
        expires = int(exp_str)
    except ValueError:
        return False
    if not _same(sig, _sign(f"{exp_str}.{nonce}")) or expires < time.time():
        return False
    with _tokens_lock:
        return token not in _revoked


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def get_db() -> Database:
    if state.db is None:
        state.open_db()
    return state.db  # type: ignore[return-value]


def record_observations(predictor: Predictor, records: list[dict[str, Any]], source: str) -> int:
    """Gözlemleri o anki model tahminiyle birlikte veritabanına yazar (kilit içinde çağrılmalı)."""
    preds = predictor.predict_batch(records)
    return get_db().add_observations(records, preds, predictor.version, source)


def require_admin(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """
    Modeli değiştiren uçları korur. Kabul edilen kimlikler:
      - X-API-Key başlığı (HACKATHON_ADMIN_API_KEY) — betikler / CI için
      - Authorization: Bearer <jeton> — /api/auth/login ile alınan panel oturumu
    Hiçbir kimlik yöntemi tanımlı değilse (geliştirme modu) uçlar açıktır.
    """
    if not settings.auth_enabled:
        return
    if settings.admin_api_key and x_api_key and _same(x_api_key, settings.admin_api_key):
        return
    token = _bearer(authorization)
    if token and _token_valid(token):
        return
    raise HTTPException(status_code=401, detail="Yetkisiz: geçerli oturum veya X-API-Key gerekli.")


def validate_categories(predictor: Predictor, records: list[dict[str, Any]]) -> None:
    """
    Modelin eğitimde görmediği kategorik değerler pandas tarafından sessizce
    NaN'a çevrilir. Bunun yerine istemciye açık bir 422 hatası döndürülür.
    """
    for col in predictor.cat_cols:
        allowed = {str(c) for c in predictor.categories.get(col, [])}
        unknown = sorted({str(r[col]) for r in records if str(r.get(col)) not in allowed})
        if unknown:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"'{col}' alanında modelin tanımadığı değer(ler) var.",
                    "unknown_values": unknown,
                    "allowed_values": sorted(allowed),
                },
            )


def check_batch_size(n: int) -> None:
    if n > settings.max_batch_records:
        raise HTTPException(
            status_code=413,
            detail=f"Tek istekte en fazla {settings.max_batch_records} kayıt gönderilebilir (gelen: {n}).",
        )


def check_hour_range(start_hour: int, end_hour: int) -> None:
    if start_hour > end_hour:
        raise HTTPException(status_code=422, detail="start_hour, end_hour değerinden büyük olamaz.")


def _records(items: list[Any]) -> list[dict[str, Any]]:
    return [item.model_dump(exclude_none=True) for item in items]


# ==============================================================================
# UYGULAMA
# ==============================================================================
app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=(
        "Sürekli öğrenen XGBoost talep tahmini, TreeSHAP açıklamaları, "
        "kavram kayması koruması, filo optimizasyonu ve dinamik kalkış çizelgesi."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# ------------------------------------------------------------------------------
# SİSTEM
# ------------------------------------------------------------------------------
system = APIRouter(prefix=settings.api_prefix, tags=["Sistem"])


@system.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if state.ready else "model_missing",
        "model_loaded": state.ready,
        "model_version": state.predictor.version if state.predictor else None,
        "detail": state.load_error,
    }


@system.get("/routes", summary="Hatlar, sıralı duraklar ve tarife aralıkları")
def list_routes() -> dict[str, Any]:
    stop_names = FleetOptimizer._load_stop_names()
    out: dict[str, Any] = {}
    for hat_id, cfg in ROUTE_CONFIGS.items():
        out[hat_id] = {
            **cfg,
            "stops": [
                {"durak_id": s, "ad": stop_names.get(s, s)} for s in cfg["stops_from_campus"]
            ],
        }
    return to_native(out)


@system.get("/stops", summary="Tüm duraklar (ID, ad, geçtiği hatlar, varsa koordinat)")
def list_stops() -> list[dict[str, Any]]:
    known = {s for cfg in ROUTE_CONFIGS.values() for s in cfg["stops_from_campus"]}
    stops = {s["durak_id"]: s for s in load_stops()}
    out = []
    for sid in sorted(known):
        item = stops.get(sid, {"durak_id": sid, "ad": sid, "lat": None, "lon": None})
        item["hatlar"] = [h for h, cfg in ROUTE_CONFIGS.items() if sid in cfg["stops_from_campus"]]
        out.append(item)
    return out


def _read_shelter_column() -> dict[str, bool]:
    """duraklar CSV'sinde kapali_durak sütunu varsa {durak_id: bool} döndürür."""
    from hackathon.ai.constants import STOPS_CSV_PATH

    if not STOPS_CSV_PATH.exists():
        return {}
    df = pd.read_csv(STOPS_CSV_PATH)
    cols = {c.lower(): c for c in df.columns}
    if "kapali_durak" not in cols:
        return {}
    truthy = {"1", "true", "evet", "e", "yes", "kapali", "kapalı"}
    return {
        str(r[cols["durak_id"]]): str(r[cols["kapali_durak"]]).strip().lower() in truthy
        for _, r in df.iterrows()
    }


@system.get("/map", summary="Harita için durak konumları, kapalı durak bilgisi ve varış süreleri")
def route_map() -> dict[str, Any]:
    """
    - Koordinatlar durak CSV'sinde (enlem/boylam) varsa oradan, yoksa temsili konumlardan.
    - kapali_durak CSV'de varsa oradan, yoksa temsili listeden.
    - varis_dk: otobüsün hattın başından kalkışından sonra her durağa kaç dakikada
      geldiği (hat uzunluğu / ortalama hız, durak arası mesafeye göre paylaştırılır).
    - yuruyus_dk: duraklar arası yaklaşık yürüme süresi (aynı hattaki duraklar için).
    """
    csv_stops = {s["durak_id"]: s for s in load_stops()}
    shelter_csv = _read_shelter_column()
    stops, approx = [], False
    pos: dict[str, tuple[float, float]] = {}
    for sid in sorted({s for cfg in ROUTE_CONFIGS.values() for s in cfg["stops_from_campus"]}):
        info = csv_stops.get(sid, {})
        lat, lon = info.get("lat"), info.get("lon")
        if lat is None or lon is None:
            lat, lon = STOP_COORDS_APPROX[sid]
            approx = True
        pos[sid] = (lat, lon)
        stops.append(
            {
                "durak_id": sid,
                "ad": info.get("ad", sid),
                "lat": lat,
                "lon": lon,
                "hatlar": [h for h, cfg in ROUTE_CONFIGS.items() if sid in cfg["stops_from_campus"]],
                "kapali_durak": shelter_csv.get(sid, sid in SHELTERED_STOPS_APPROX),
            }
        )

    arrival: dict[str, dict[str, dict[str, float]]] = {}
    one_way: dict[str, float] = {}
    for hat, cfg in ROUTE_CONFIGS.items():
        one_way[hat] = round(cfg["route_length_km"] / AVG_SPEED_KMH * 60, 1)
        arrival[hat] = {}
        for yon, order in (("donus", cfg["stops_from_campus"]), ("gidis", cfg["stops_from_campus"][::-1])):
            seg = [haversine_m(*pos[a], *pos[b]) for a, b in zip(order, order[1:])]
            total = sum(seg) or 1.0
            cum, out = 0.0, {order[0]: 0.0}
            for sid, d in zip(order[1:], seg):
                cum += d
                out[sid] = round(cum / total * one_way[hat], 1)
            arrival[hat][yon] = out

    ids = list(pos)
    walk = {
        a: {b: round(haversine_m(*pos[a], *pos[b]) * WALK_DETOUR_FACTOR / WALK_M_PER_MIN, 1) for b in ids if b != a}
        for a in ids
    }
    return {
        "temsili": approx,
        "kapali_temsili": not shelter_csv,
        "stops": stops,
        "routes": {h: cfg["stops_from_campus"] for h, cfg in ROUTE_CONFIGS.items()},
        "tek_yon_dk": one_way,
        "varis_dk": arrival,
        "yuruyus_dk": walk,
    }


@system.get(
    "/context",
    summary="Konum ve takvimden tahmin formunu otomatik doldur",
    description=(
        "En yakın durak (durak CSV'sinde enlem/boylam varsa), anlık hava (Open-Meteo), "
        "resmi tatil, akademik takvim ve İstanbul saatine göre saat/gün/ay önerir."
    ),
)
def context(
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
) -> dict[str, Any]:
    if (lat is None) != (lon is None):
        raise HTTPException(status_code=422, detail="lat ve lon birlikte gönderilmelidir.")
    return build_context(
        lat,
        lon,
        default_location=(settings.default_lat, settings.default_lon),
        calendar_path=settings.academic_calendar_path,
        external=settings.external_lookups,
    )


@system.get("/vehicles", summary="Araç tipleri ve yakıt fiyatı")
def list_vehicles() -> dict[str, Any]:
    return {"vehicles": BUS_SPECS, "diesel_price_tl": DIESEL_PRICE_TL}


# ------------------------------------------------------------------------------
# YÖNETİCİ GİRİŞİ
# ------------------------------------------------------------------------------
auth_router = APIRouter(prefix=f"{settings.api_prefix}/auth", tags=["Yönetici Girişi"])


@auth_router.post("/login", response_model=LoginResponse, summary="Yönetici girişi, oturum jetonu döner")
def login(body: LoginRequest) -> LoginResponse:
    if settings.admin_password:
        user_ok = _same(body.username.strip(), settings.admin_username)
        pass_ok = _same(body.password, settings.admin_password)
        if not (user_ok and pass_ok):
            time.sleep(0.4)  # deneme-yanılmayı yavaşlat
            raise HTTPException(status_code=401, detail="Kullanıcı adı veya şifre hatalı.")
    elif settings.auth_enabled:
        raise HTTPException(
            status_code=503,
            detail="Şifreyle giriş kapalı. HACKATHON_ADMIN_PASSWORD ortam değişkenini tanımlayın.",
        )
    token, expires = _issue_token()
    return LoginResponse(access_token=token, expires_at=expires, auth_enabled=settings.auth_enabled)


@auth_router.get("/me", summary="Oturum geçerli mi?", dependencies=[Depends(require_admin)])
def me() -> dict[str, Any]:
    return {"ok": True, "auth_enabled": settings.auth_enabled, "username": settings.admin_username}


@auth_router.post("/logout", response_model=MessageResponse, summary="Oturumu kapat")
def logout(authorization: str | None = Header(default=None)) -> MessageResponse:
    token = _bearer(authorization)
    if token and _token_valid(token):
        now = time.time()
        with _tokens_lock:
            for t in [t for t, exp in _revoked.items() if exp < now]:
                _revoked.pop(t, None)
            _revoked[token] = float(token.split(".")[0])
    return MessageResponse(message="Oturum kapatıldı.")


# ------------------------------------------------------------------------------
# MODEL YÖNETİMİ
# ------------------------------------------------------------------------------
model_router = APIRouter(prefix=f"{settings.api_prefix}/model", tags=["Model Yönetimi"])


@model_router.get("/info", summary="Aktif model metadata bilgisi")
def model_info() -> dict[str, Any]:
    predictor = get_predictor()
    with state.lock:
        return to_native(predictor.metadata)


@model_router.get("/versions", summary="Diskte saklanan model versiyonları")
def model_versions() -> dict[str, Any]:
    versions: list[dict[str, Any]] = []
    if VERSIONS_DIR.exists():
        for path in VERSIONS_DIR.glob("xgb_demand_v*.json"):
            match = re.search(r"_v(\d+)\.json$", path.name)
            if match:
                stat = path.stat()
                versions.append(
                    {"version": int(match.group(1)), "file": path.name, "size_bytes": stat.st_size}
                )
    versions.sort(key=lambda v: v["version"])
    return {
        "active_version": state.predictor.version if state.predictor else None,
        "versions": versions,
    }


@model_router.get("/learning-log", summary="Öğrenme geçmişi (learning_log.json)")
def learning_log(limit: int = Query(50, ge=1, le=1000)) -> dict[str, Any]:
    if not LEARNING_LOG_PATH.exists():
        return {"total": 0, "entries": []}
    logs = json.loads(LEARNING_LOG_PATH.read_text(encoding="utf-8"))
    return {"total": len(logs), "entries": to_native(logs[-limit:])}


@model_router.post(
    "/reload",
    summary="Diskteki modeli belleğe yeniden yükle",
    response_model=MessageResponse,
    dependencies=[Depends(require_admin)],
)
def model_reload() -> MessageResponse:
    state.load()
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.load_error)
    return MessageResponse(message="Model yeniden yüklendi.", data={"version": state.predictor.version})


@model_router.post(
    "/train",
    summary="Temel modeli (v1) sıfırdan eğit",
    description="Tarihsel CSV'den v1 modelini eğitir, deneyim havuzunu ve öğrenme günlüğünü sıfırlar.",
    dependencies=[Depends(require_admin)],
)
def model_train() -> dict[str, Any]:
    with state.lock:
        metrics = train_model(DEFAULT_CSV_PATH)
        state.load()
        if state.predictor is not None:
            state.predictor.reset_drift_guard()
    return {"trained": True, "metrics": to_native(metrics)}


# ------------------------------------------------------------------------------
# TAHMİN
# ------------------------------------------------------------------------------
predict_router = APIRouter(prefix=f"{settings.api_prefix}/predict", tags=["Talep Tahmini"])


@predict_router.post("", response_model=PredictResponse, summary="Tek durak / saat tahmini")
def predict_single(body: DemandRecord) -> PredictResponse:
    predictor = get_predictor()
    record = body.model_dump()
    validate_categories(predictor, [record])
    with state.lock:
        pred = predictor.predict_batch([record])[0]
        return PredictResponse(model_version=predictor.version, tahmini_yolcu=pred)


@predict_router.post("/batch", response_model=BatchPredictResponse, summary="Toplu tahmin")
def predict_batch(body: BatchPredictRequest) -> BatchPredictResponse:
    predictor = get_predictor()
    check_batch_size(len(body.records))
    records = _records(body.records)
    validate_categories(predictor, records)
    with state.lock:
        preds = predictor.predict_batch(records)
        return BatchPredictResponse(model_version=predictor.version, predictions=preds)


@predict_router.post("/day", response_model=DayPredictResponse, summary="Bir durak için saatlik gün profili")
def predict_day(body: DayPredictRequest) -> DayPredictResponse:
    predictor = get_predictor()
    check_hour_range(body.start_hour, body.end_hour)
    params = body.model_dump()
    validate_categories(predictor, [params])
    with state.lock:
        hourly = predictor.predict_day(**params)
        version = predictor.version
    peak = max(hourly, key=lambda h: h["tahmini_yolcu"])
    return DayPredictResponse(
        model_version=version,
        durak_id=body.durak_id,
        hourly=hourly,
        toplam_yolcu=sum(h["tahmini_yolcu"] for h in hourly),
        pik_saat=peak["saat"],
    )


# ------------------------------------------------------------------------------
# AÇIKLANABİLİR YAPAY ZEKA (TreeSHAP)
# ------------------------------------------------------------------------------
explain_router = APIRouter(prefix=f"{settings.api_prefix}/explain", tags=["Açıklanabilirlik (SHAP)"])


@explain_router.post("", summary="Tek tahminin özellik bazlı SHAP gerekçeleri")
def explain_single(body: ExplainRequest) -> dict[str, Any]:
    predictor = get_predictor()
    params = body.model_dump()
    top_k = params.pop("top_k")
    validate_categories(predictor, [params])
    with state.lock:
        result = state.explainer.explain_record(params, top_k=top_k)
    return to_native(result)


@explain_router.post("/global", summary="Küresel özellik önemi (ortalama |SHAP|)")
def explain_global(body: GlobalImportanceRequest | None = None) -> dict[str, Any]:
    predictor = get_predictor()
    body = body or GlobalImportanceRequest()

    if body.records:
        check_batch_size(len(body.records))
        records: list[dict[str, Any]] | pd.DataFrame = _records(body.records)
        validate_categories(predictor, records)
        source = "request"
    else:
        n = body.sample_size or settings.default_global_shap_sample
        if REPLAY_BUFFER_PATH.exists():
            df, source = pd.read_csv(REPLAY_BUFFER_PATH), "replay_buffer"
        elif DEFAULT_CSV_PATH.exists():
            df, source = pd.read_csv(DEFAULT_CSV_PATH), "training_csv"
        else:
            raise HTTPException(status_code=422, detail="Örneklem için kayıt gönderin; sunucuda veri bulunamadı.")
        records = df.sample(n=min(n, len(df)), random_state=42)[predictor.features]

    with state.lock:
        ranking = state.explainer.global_importance(records)
        version = predictor.version
    return {
        "model_version": version,
        "sample_source": source,
        "sample_size": len(records),
        "ranking": to_native(ranking),
    }


# ------------------------------------------------------------------------------
# SÜREKLİ ÖĞRENME & KAVRAM KAYMASI
# ------------------------------------------------------------------------------
learn_router = APIRouter(
    prefix=f"{settings.api_prefix}/learn",
    tags=["Sürekli Öğrenme"],
    dependencies=[Depends(require_admin)],
)


@learn_router.post(
    "/observe",
    summary="Kapalı devre öğrenme (eşik tabanlı)",
    description="Gerçekleşen yolcu sayılarını tahminle kıyaslar; gerekirse artımlı öğrenme yapar.",
)
def learn_observe(body: ObserveRequest) -> dict[str, Any]:
    predictor = get_predictor()
    check_batch_size(len(body.records))
    records = _records(body.records)
    validate_categories(predictor, records)
    with state.lock:
        record_observations(predictor, records, "observe")
        result = predictor.observe_and_learn(
            records, auto_update_on_drift_only=body.auto_update_on_drift_only
        )
    return to_native(result)


@learn_router.post(
    "/observe-guarded",
    summary="Korumalı öğrenme (DriftGuard)",
    description=(
        "Geçici anomalileri (maç, konser) reddeder; yalnızca çok günlü ve yönlü "
        "tutarlı kavram kaymasında temizlenmiş veriyle modeli günceller. "
        "Gün bazlı analiz için kayıtlara `tarih` alanı ekleyin."
    ),
)
def learn_observe_guarded(body: GuardedObserveRequest) -> dict[str, Any]:
    predictor = get_predictor()
    check_batch_size(len(body.records))
    records = _records(body.records)
    validate_categories(predictor, records)
    with state.lock:
        record_observations(predictor, records, "observe-guarded")
        result = predictor.observe_with_guard(records)
    return to_native(result)


@learn_router.post(
    "/incremental",
    summary="Doğrudan artımlı öğrenme (drift kontrolü olmadan)",
)
def learn_incremental(body: IncrementalLearnRequest) -> dict[str, Any]:
    predictor = get_predictor()
    check_batch_size(len(body.records))
    records = _records(body.records)
    validate_categories(predictor, records)

    kwargs: dict[str, Any] = {"replay_sample_size": body.replay_sample_size}
    if body.new_data_weight is not None:
        kwargs["new_data_weight"] = body.new_data_weight
    if body.n_new_trees is not None:
        kwargs["n_new_trees"] = body.n_new_trees
    if body.learning_rate is not None:
        kwargs["learning_rate"] = body.learning_rate

    with state.lock:
        record_observations(predictor, records, "incremental")
        report = incremental_learn(pd.DataFrame(records), **kwargs)
        predictor.reload()
    return {"updated": True, **to_native(report)}


drift_router = APIRouter(prefix=f"{settings.api_prefix}/drift", tags=["Sürekli Öğrenme"])


@drift_router.get("/state", summary="DriftGuard iç durumu")
def drift_state() -> dict[str, Any]:
    guard = get_predictor().drift_guard
    return {
        "consecutive_drift_days": guard.consecutive_drift_days,
        "page_hinkley_stat": guard.page_hinkley_stat,
        "last_drift_sign": guard._last_drift_sign,
        "baseline_mae": guard.baseline_mae,
        "mae_threshold": guard.mae_threshold,
        "min_persistence_days": guard.min_persistence_days,
        "min_directional_consistency": guard.min_directional_consistency,
    }


@drift_router.post(
    "/reset",
    summary="DriftGuard sayaçlarını sıfırla",
    response_model=MessageResponse,
    dependencies=[Depends(require_admin)],
)
def drift_reset() -> MessageResponse:
    predictor = get_predictor()
    with state.lock:
        predictor.reset_drift_guard()
    return MessageResponse(message="DriftGuard durumu sıfırlandı.")


# ------------------------------------------------------------------------------
# FİLO OPTİMİZASYONU
# ------------------------------------------------------------------------------
optimize_router = APIRouter(prefix=f"{settings.api_prefix}/optimize", tags=["Filo Optimizasyonu"])


def _scenario_records_for_route(hat_id: str, yon: str, extra: dict[str, Any]) -> list[dict[str, Any]]:
    """Kategori doğrulaması için hattın tüm duraklarını kayıt listesine çevirir."""
    stops = ROUTE_CONFIGS[hat_id]["stops_from_campus"]
    return [{"durak_id": s, "hat_id": hat_id, "yon": yon, **extra} for s in stops]


@optimize_router.post("/hour", summary="Tek saat için durak bazlı yük ve filo kararı")
def optimize_hour(body: OptimizeHourRequest) -> dict[str, Any]:
    predictor = get_predictor()
    params = body.model_dump()
    validate_categories(
        predictor,
        _scenario_records_for_route(
            body.hat_id, body.yon, {"universite_durumu": body.universite_durumu}
        ),
    )
    with state.lock:
        result = state.optimizer.optimize_route_hour(**params)
    return to_native(result.__dict__)


@optimize_router.post("/day", summary="Günlük filo planı ve 30 günlük tasarruf projeksiyonu")
def optimize_day(body: OptimizeDayRequest) -> dict[str, Any]:
    predictor = get_predictor()
    check_hour_range(body.start_hour, body.end_hour)
    validate_categories(
        predictor,
        _scenario_records_for_route(
            body.hat_id, body.yon, {"universite_durumu": body.universite_durumu}
        ),
    )
    with state.lock:
        result = state.optimizer.simulate_daily_fleet(**body.model_dump())
    return to_native(result)


# ------------------------------------------------------------------------------
# DİNAMİK KALKIŞ ÇİZELGESİ
# ------------------------------------------------------------------------------
schedule_router = APIRouter(prefix=f"{settings.api_prefix}/schedule", tags=["Dinamik Çizelge"])


@schedule_router.post(
    "/hour",
    summary="Verilen talep ve sefer sayısı için kalkış dakikaları",
    description="Model çağırmaz; sabit aralıklı tarife ile optimize edilmiş tarifeyi kıyaslar.",
)
def schedule_hour(body: ScheduleHourRequest) -> dict[str, Any]:
    result = state.scheduler.optimize_hour_schedule(**body.model_dump())
    return to_native(result.to_dict())


@schedule_router.post(
    "/from-scenario",
    response_model=ScheduleFromScenarioResponse,
    summary="Tahmin → filo kararı → dakika çizelgesi (uçtan uca)",
)
def schedule_from_scenario(body: ScheduleFromScenarioRequest) -> ScheduleFromScenarioResponse:
    predictor = get_predictor()
    params = body.model_dump()
    arrival_profile = params.pop("arrival_profile")
    peak_minute = params.pop("peak_minute")
    validate_categories(
        predictor,
        _scenario_records_for_route(
            body.hat_id, body.yon, {"universite_durumu": body.universite_durumu}
        ),
    )
    with state.lock:
        opt = state.optimizer.optimize_route_hour(**params)
    schedule = state.scheduler.schedule_from_optimization_result(
        opt, arrival_profile=arrival_profile, peak_minute=peak_minute
    )
    return ScheduleFromScenarioResponse(
        optimization=to_native(opt.__dict__),
        schedule=to_native(schedule.to_dict()),
    )


@schedule_router.post(
    "/occupancy",
    summary="Sefer × durak doluluk matrisi (mevcut tarife ve AI planı)",
    description=(
        "Her seferin her duraktaki tahmini yükünü ve doluluk yüzdesini döndürür. "
        "Mevcut sabit tarife ile AI planı aynı pik dalga varsayımıyla hesaplanır."
    ),
)
def schedule_occupancy(body: OccupancyRequest) -> dict[str, Any]:
    predictor = get_predictor()
    params = body.model_dump()
    peak_minute = params.pop("peak_minute")
    validate_categories(
        predictor,
        _scenario_records_for_route(
            body.hat_id, body.yon, {"universite_durumu": body.universite_durumu}
        ),
    )
    with state.lock:
        opt = state.optimizer.optimize_route_hour(**params, include_shap=False)
    return to_native(build_occupancy(opt, state.scheduler, peak_minute=peak_minute))


# ------------------------------------------------------------------------------
# SAHA GÖZLEMLERİ & GEÇMİŞ
# ------------------------------------------------------------------------------
history_router = APIRouter(
    prefix=settings.api_prefix,
    tags=["Saha Gözlemleri"],
    dependencies=[Depends(require_admin)],
)


@history_router.post(
    "/observations",
    response_model=MessageResponse,
    summary="Saha gözlemlerini kaydet (modeli güncellemeden)",
)
def add_observations(body: RecordObservationsRequest) -> MessageResponse:
    predictor = get_predictor()
    check_batch_size(len(body.records))
    records = _records(body.records)
    validate_categories(predictor, records)
    with state.lock:
        n = record_observations(predictor, records, "kayit")
    return MessageResponse(message=f"{n} gözlem kaydedildi.", data={"saved": n})


@history_router.get("/history/daily", summary="Günlük gözlenen ve tahmin edilen yolcu özeti")
def history_daily(
    days: int = Query(14, ge=1, le=365),
    hat_id: str | None = Query(None, pattern="^(14A|14B)$"),
) -> dict[str, Any]:
    db = get_db()
    return {
        "total_observations": db.observation_count(),
        "days": db.daily_history(days=days, hat_id=hat_id),
    }


# ------------------------------------------------------------------------------
# FİLO (ARAÇ KAYITLARI — SQLite)
# ------------------------------------------------------------------------------
fleet_router = APIRouter(
    prefix=f"{settings.api_prefix}/fleet",
    tags=["Filo"],
    dependencies=[Depends(require_admin)],
)


@fleet_router.get("", response_model=list[Vehicle], summary="Araçları listele")
def fleet_list(
    hat_id: str | None = Query(None, pattern="^(14A|14B)$"),
    durum: str | None = Query(None, pattern="^(seferde|beklemede|bakimda)$"),
) -> list[dict[str, Any]]:
    return get_db().list_vehicles(hat_id=hat_id, durum=durum)


@fleet_router.post("", response_model=Vehicle, status_code=201, summary="Araç ekle")
def fleet_create(body: VehicleCreate) -> dict[str, Any]:
    try:
        return get_db().create_vehicle(body.model_dump())
    except DuplicatePlate:
        raise HTTPException(status_code=409, detail=f"{body.plaka} plakalı araç zaten kayıtlı.")


@fleet_router.get("/{vehicle_id}", response_model=Vehicle, summary="Araç detayı")
def fleet_get(vehicle_id: int) -> dict[str, Any]:
    vehicle = get_db().get_vehicle(vehicle_id)
    if vehicle is None:
        raise HTTPException(status_code=404, detail="Araç bulunamadı.")
    return vehicle


@fleet_router.patch("/{vehicle_id}", response_model=Vehicle, summary="Araç güncelle")
def fleet_update(vehicle_id: int, body: VehicleUpdate) -> dict[str, Any]:
    try:
        vehicle = get_db().update_vehicle(vehicle_id, body.model_dump(exclude_unset=True))
    except DuplicatePlate:
        raise HTTPException(status_code=409, detail=f"{body.plaka} plakalı araç zaten kayıtlı.")
    if vehicle is None:
        raise HTTPException(status_code=404, detail="Araç bulunamadı.")
    return vehicle


@fleet_router.delete("/{vehicle_id}", response_model=MessageResponse, summary="Araç sil")
def fleet_delete(vehicle_id: int) -> MessageResponse:
    if not get_db().delete_vehicle(vehicle_id):
        raise HTTPException(status_code=404, detail="Araç bulunamadı.")
    return MessageResponse(message="Araç silindi.")


# ------------------------------------------------------------------------------
# ROUTER KAYITLARI & ARAYÜZ
# ------------------------------------------------------------------------------
for router in (
    system,
    auth_router,
    model_router,
    predict_router,
    explain_router,
    learn_router,
    drift_router,
    optimize_router,
    schedule_router,
    history_router,
    fleet_router,
):
    app.include_router(router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    target = "/ui/" if settings.serve_ui and settings.ui_dir.exists() else "/docs"
    return RedirectResponse(url=target)


if settings.serve_ui and settings.ui_dir.exists():
    app.mount("/ui", StaticFiles(directory=settings.ui_dir, html=True), name="ui")
"""
FastAPI uçları için uçtan uca testler.

Gerçek `models/` klasörünü bozmamak için veri dosyaları geçici bir dizine
kopyalanır ve testler orada çalışır (model yolları göreli: models/, data/).
"""
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO = {
    "hat_id": "14B",
    "yon": "gidis",
    "universite_durumu": "normal",
    "haftanin_gunu": 0,
    "ay": 10,
    "resmi_tatil": 0,
    "sicaklik_c": 12.0,
    "yagis_orani": 0.1,
}
RECORD = {**SCENARIO, "durak_id": "D01", "saat": 8}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("api")
    # Gerçek veritabanı (data/rota.db) kopyalanmaz: testler boş bir veritabanıyla başlar
    shutil.copytree(PROJECT_ROOT / "data", workdir / "data", ignore=shutil.ignore_patterns("*.db", "*.db-*"))
    mp = pytest.MonkeyPatch()
    mp.chdir(workdir)
    mp.delenv("HACKATHON_ADMIN_API_KEY", raising=False)

    from hackathon.api.app import app

    with TestClient(app) as c:
        # Geçici dizinde model yok -> önce temel eğitim
        assert c.get("/api/health").json()["model_loaded"] is False
        r = c.post("/api/model/train")
        assert r.status_code == 200, r.text
        yield c
    mp.undo()


def test_health_and_meta(client):
    h = client.get("/api/health").json()
    assert h["model_loaded"] and h["model_version"] == 1
    assert "14A" in client.get("/api/routes").json()
    assert client.get("/api/stops").status_code == 200
    assert "standard" in client.get("/api/vehicles").json()["vehicles"]
    assert client.get("/api/model/info").json()["version"] == 1
    assert client.get("/api/model/versions").json()["versions"][0]["version"] == 1


def test_predict_endpoints(client):
    r = client.post("/api/predict", json=RECORD)
    assert r.status_code == 200 and r.json()["tahmini_yolcu"] >= 0

    r = client.post("/api/predict/batch", json={"records": [RECORD, {**RECORD, "saat": 17}]})
    assert len(r.json()["predictions"]) == 2

    r = client.post("/api/predict/day", json={**SCENARIO, "durak_id": "D01"})
    body = r.json()
    assert len(body["hourly"]) == 16 and 7 <= body["pik_saat"] <= 22


def test_validation_errors(client):
    assert client.post("/api/predict", json={**RECORD, "durak_id": "D99"}).status_code == 422
    assert client.post("/api/predict", json={**RECORD, "yon": "x"}).status_code == 422
    assert client.post("/api/predict", json={**RECORD, "saat": 25}).status_code == 422
    r = client.post("/api/predict/day", json={**SCENARIO, "durak_id": "D01", "start_hour": 20, "end_hour": 8})
    assert r.status_code == 422


def test_explain(client):
    r = client.post("/api/explain", json={**RECORD, "top_k": 3})
    body = r.json()
    assert r.status_code == 200 and len(body["top_reasons"]) == 3
    total = body["base_value"] + sum(c["shap_value"] for c in body["contributions"])
    assert abs(total - body["raw_prediction"]) < 0.2

    r = client.post("/api/explain/global", json={"sample_size": 50})
    assert r.status_code == 200 and len(r.json()["ranking"]) == 10


def test_optimize_and_schedule(client):
    r = client.post("/api/optimize/hour", json={**SCENARIO, "saat": 8})
    assert r.status_code == 200 and r.json()["stop_breakdown"]

    r = client.post("/api/optimize/day", json={**SCENARIO, "start_hour": 7, "end_hour": 9})
    assert len(r.json()["hourly_plan"]) == 3

    r = client.post(
        "/api/schedule/hour",
        json={"hat_id": "14B", "yon": "gidis", "saat": 8, "num_trips": 8, "corridor_peak_demand": 400},
    )
    assert r.status_code == 200 and len(r.json()["dynamic_departures"]) == 8

    r = client.post("/api/schedule/from-scenario", json={**SCENARIO, "saat": 8, "include_shap": False})
    assert r.status_code == 200 and "schedule" in r.json()


def test_continual_learning(client):
    """Veriden bağımsız: gözlemler modelin tahmininin belirgin şekilde üstünde üretilir."""
    base = [{**RECORD, "durak_id": f"D0{i % 9 + 1}", "saat": 7 + i % 10} for i in range(30)]
    preds = client.post("/api/predict/batch", json={"records": base}).json()["predictions"]
    threshold = client.get("/api/drift/state").json()["mae_threshold"]
    obs = [{**r, "yolcu_sayisi": p + 4 * threshold} for r, p in zip(base, preds)]

    # Tek pencere, yüksek ve tek yönlü sapma -> geçici anomali, güncelleme yok
    client.post("/api/drift/reset")
    r = client.post("/api/learn/observe-guarded", json={"records": obs}).json()
    assert r["updated"] is False
    assert r["drift_analysis"]["status"] == "TRANSIENT_ANOMALY"
    assert client.get("/api/drift/state").json()["consecutive_drift_days"] == 1

    # İkinci ardışık pencere -> kavram kayması onaylanır, model v2 olur
    r = client.post("/api/learn/observe-guarded", json={"records": obs}).json()
    assert r["updated"] is True and r["version"] == 2

    r = client.post("/api/learn/incremental", json={"records": obs, "n_new_trees": 10}).json()
    assert r["version"] == 3
    assert client.get("/api/health").json()["model_version"] == 3
    assert client.get("/api/model/learning-log").json()["total"] == 3


def test_drift_threshold_scales_with_model_error(client):
    state = client.get("/api/drift/state").json()
    assert state["mae_threshold"] >= 3.5
    assert state["mae_threshold"] >= 1.5 * state["baseline_mae"] - 1e-6

def test_admin_key(client, monkeypatch):
    from hackathon.api import app as app_module
    from hackathon.api.config import Settings

    monkeypatch.setattr(app_module, "settings", Settings(admin_api_key="gizli"))
    assert client.post("/api/drift/reset").status_code == 401
    assert client.post("/api/drift/reset", headers={"X-API-Key": "gizli"}).status_code == 200
    # Okuma uçları anahtar istemez
    assert client.post("/api/predict", json=RECORD).status_code == 200


def test_login_flow(client, monkeypatch):
    from hackathon.api import app as app_module
    from hackathon.api.config import Settings

    monkeypatch.setattr(app_module, "settings", Settings(admin_username="admin", admin_password="şifre1"))
    assert client.post("/api/drift/reset").status_code == 401
    bad = client.post("/api/auth/login", json={"username": "admin", "password": "yanlis"})
    assert bad.status_code == 401

    r = client.post("/api/auth/login", json={"username": "admin", "password": "şifre1"})
    assert r.status_code == 200
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/api/auth/me", headers=h).status_code == 200
    assert client.post("/api/drift/reset", headers=h).status_code == 200

    client.post("/api/auth/logout", headers=h)
    assert client.get("/api/auth/me", headers=h).status_code == 401


def test_occupancy_matrix(client):
    """Veriden bağımsız: matrisin yapısını ve pik dalga hesabını doğrular."""
    for saat in (8, 12, 17):
        r = client.post("/api/schedule/occupancy", json={**SCENARIO, "hat_id": "14A", "saat": saat})
        assert r.status_code == 200, r.text
        body = r.json()
        n_stops = len(body["stops"])
        onboard = [s["cumulative_onboard"] for s in body["stops"]]

        for plan_name in ("baseline", "ai"):
            plan = body[plan_name]
            trips = plan["trips"]
            # Her sefer için her durakta bir değer olmalı
            assert all(len(t["stop_occupancy_pct"]) == n_stops for t in trips)
            # Talep payları toplamı 1 (saatlik yolcunun tamamı seferlere dağıtılır)
            assert abs(sum(t["demand_share"] for t in trips) - 1.0) < 0.01
            # Durak yükü = araç içi birikim × sefer payı
            for t in trips:
                for c, load in zip(onboard, t["stop_loads"]):
                    assert abs(load - c * t["demand_share"]) < 0.11
            # En yoğun sefer gerçekten en yüksek yükü taşıyan sefer olmalı
            assert plan["busiest_peak_load"] == max(t["peak_load"] for t in trips)

        # Pik dalga: mevcut tarifede en yoğun sefer, eşit dağılımdan belirgin yoğun olmalı
        shares = [t["demand_share"] for t in body["baseline"]["trips"]]
        if len(shares) > 1:
            assert max(shares) > 1.3 / len(shares)


# ==============================================================================
# FİLO (SQLite)
# ==============================================================================
def test_fleet_crud(client):
    r = client.post(
        "/api/fleet",
        json={"plaka": "24abc101", "hat_id": "14A", "arac_tipi": "standard", "durum": "seferde",
              "surucu": "Ali Yılmaz", "kilometre": 186400, "yakit_pct": 72, "sonraki_bakim": "2027-01-18"},
    )
    assert r.status_code == 201, r.text
    v = r.json()
    assert v["plaka"] == "24 ABC 101" and v["sonraki_bakim"] == "2027-01-18"

    # Aynı plaka (farklı yazımla) reddedilir
    dup = client.post("/api/fleet", json={"plaka": "24 ABC 101", "hat_id": "14B", "arac_tipi": "midibus"})
    assert dup.status_code == 409
    assert client.post("/api/fleet", json={"plaka": "XX", "hat_id": "14A", "arac_tipi": "midibus"}).status_code == 422

    r = client.patch(f"/api/fleet/{v['id']}", json={"durum": "bakimda", "yakit_pct": 40})
    assert r.json()["durum"] == "bakimda" and r.json()["yakit_pct"] == 40 and r.json()["surucu"] == "Ali Yılmaz"

    assert len(client.get("/api/fleet", params={"hat_id": "14A"}).json()) == 1
    assert client.get("/api/fleet", params={"hat_id": "14B"}).json() == []
    assert client.delete(f"/api/fleet/{v['id']}").status_code == 200
    assert client.get(f"/api/fleet/{v['id']}").status_code == 404


# ==============================================================================
# SAHA GÖZLEMLERİ & GEÇMİŞ
# ==============================================================================
def test_observations_and_daily_history(client):
    recs = [
        {**RECORD, "durak_id": "D09", "saat": 8, "yolcu_sayisi": 30, "tarih": "2026-12-10"},
        {**RECORD, "durak_id": "D10", "saat": 9, "yolcu_sayisi": 12, "tarih": "2026-12-10"},
        {**RECORD, "durak_id": "D09", "saat": 8, "yolcu_sayisi": 25, "tarih": "2026-12-11"},
    ]
    before = client.get("/api/history/daily").json()["total_observations"]
    r = client.post("/api/observations", json={"records": recs})
    assert r.status_code == 200 and r.json()["data"]["saved"] == 3
    assert client.post("/api/observations", json={"records": [{**recs[0], "tarih": "10.12.2026"}]}).status_code == 422

    hist = client.get("/api/history/daily", params={"days": 30}).json()
    assert hist["total_observations"] == before + 3
    day = next(d for d in hist["days"] if d["tarih"] == "2026-12-10")
    assert day["kayit"] == 2 and day["gozlenen"] == 42 and day["en_yogun_durak"] == "D09"
    assert day["tahmin"] >= 0 and day["mae"] is not None


# ==============================================================================
# BAĞLAM (konum → form)
# ==============================================================================
def test_context_autofill(client, monkeypatch):
    import datetime as dt
    import pandas as pd
    from hackathon.api import context as ctx

    # Test duraklarına koordinat ekle
    stops = pd.read_csv("data/duraklar_14ab.csv")
    stops["enlem"] = [39.70 + i * 0.002 for i in range(len(stops))]
    stops["boylam"] = 39.50
    stops.to_csv("data/duraklar_14ab.csv", index=False)

    now = dt.datetime.now(ctx.TZ)

    def fake_fetch(url, timeout=4.0):
        if "open-meteo" in url:
            stamp = now.strftime("%Y-%m-%dT%H:00")
            return {"current": {"temperature_2m": -4.2, "precipitation": 0.3},
                    "hourly": {"time": [stamp], "precipitation_probability": [70]}}
        if "nager" in url:
            return [{"date": "2026-01-01"}]
        raise AssertionError(url)

    monkeypatch.setattr(ctx, "fetch_json", fake_fetch)
    ctx._cache.clear()

    # D09 koordinatına çok yakın bir nokta
    r = client.get("/api/context", params={"lat": 39.70 + 8 * 0.002 + 0.0001, "lon": 39.5001})
    body = r.json()
    assert r.status_code == 200, body
    assert body["en_yakin_durak"]["durak_id"] == "D09" and body["en_yakin_durak"]["mesafe_m"] < 50
    o = body["oneri"]
    assert o["durak_id"] == "D09" and o["hat_id"] == "14B"
    assert o["sicaklik_c"] == -4.2 and o["yagis_orani"] == 0.7
    assert 7 <= o["saat"] <= 22 and o["haftanin_gunu"] == now.weekday() and o["ay"] == now.month

    # Kampüs durağında yön her zaman merkeze dönüş
    r = client.get("/api/context", params={"lat": 39.70, "lon": 39.50}).json()
    assert r["oneri"]["durak_id"] == "D01" and r["oneri"]["yon"] == "donus"

    # Konumsuz istek: varsayılan konum, durak önerisi yok
    r = client.get("/api/context").json()
    assert r["konum"]["kaynak"] == "varsayilan" and r["oneri"]["durak_id"] is None
    assert client.get("/api/context", params={"lat": 39.7}).status_code == 422

    # Dış servis hatası -> hava boş, tatil sabit listeden
    ctx._cache.clear()
    monkeypatch.setattr(ctx, "fetch_json", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    r = client.get("/api/context").json()
    assert r["oneri"]["sicaklik_c"] is None and "sabit" in r["kaynaklar"]["resmi_tatil"]


def test_occupancy_levels_use_seats(client):
    from hackathon.core.occupancy import _status

    # Standart otobüs: 32 koltuk, konfor 58, kapasite 90
    assert _status(30, 90, 58, 32) == "RAHAT"
    assert _status(47, 90, 58, 32) == "AYAKTA YOLCU VAR"
    assert _status(70, 90, 58, 32) == "KRİTİK YOĞUN"
    assert _status(95, 90, 58, 32) == "KAPASİTE AŞIMI"

    body = client.post("/api/schedule/occupancy", json={**SCENARIO, "hat_id": "14A", "saat": 8}).json()
    for t in body["baseline"]["trips"]:
        assert len(t["stop_status"]) == len(body["stops"])
        assert set(t["stop_status"]) <= set(body["levels"])
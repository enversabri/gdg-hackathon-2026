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
    shutil.copytree(PROJECT_ROOT / "data", workdir / "data")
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
    obs = [{**RECORD, "durak_id": f"D0{i % 9 + 1}", "saat": 7 + i % 10, "yolcu_sayisi": 40} for i in range(30)]

    # Tek pencere, yüksek sapma -> geçici anomali, güncelleme yok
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
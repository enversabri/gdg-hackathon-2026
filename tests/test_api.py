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
        # Yönetim uçları için varsayılan yönetici hesabıyla oturum aç
        from hackathon.api.config import settings as live_settings

        token = c.post(
            "/api/auth/login",
            json={"username": live_settings.admin_username, "password": live_settings.admin_password},
        ).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {token}"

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
    assert client.post("/api/drift/reset", headers={"Authorization": ""}).status_code == 401
    assert client.post("/api/drift/reset", headers={"Authorization": "", "X-API-Key": "gizli"}).status_code == 200
    # Okuma uçları anahtar istemez
    assert client.post("/api/predict", json=RECORD).status_code == 200


def test_login_flow(client, monkeypatch):
    from hackathon.api import app as app_module
    from hackathon.api.config import Settings

    monkeypatch.setattr(app_module, "settings", Settings(admin_username="admin", admin_password="şifre1"))
    assert client.post("/api/drift/reset", headers={"Authorization": ""}).status_code == 401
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
    from hackathon.api import context as ctx

    now = dt.datetime.now(ctx.TZ)
    saat = min(22, max(7, now.hour))
    today = now.date()
    days = [(today + dt.timedelta(days=i)).isoformat() for i in range(7)]
    calls = []

    def fake_fetch(url, timeout=4.0):
        calls.append(url)
        if "open-meteo" in url:
            times = [f"{d}T{h:02d}:00" for d in days for h in range(24)]
            # Şu an: -4.2 °C, 1.0 mm/saat yağış, %70 ihtimal. Diğer saatler: 5 °C, kuru
            temp = [-4.2 if t == f"{days[0]}T{saat:02d}:00" else 5.0 for t in times]
            mm = [1.0 if t == f"{days[0]}T{saat:02d}:00" else 0.0 for t in times]
            prob = [70 if t == f"{days[0]}T{saat:02d}:00" else 10 for t in times]
            return {"hourly": {"time": times, "temperature_2m": temp, "precipitation": mm, "precipitation_probability": prob}}
        if "nager" in url:
            return [{"date": "2026-01-01"}]
        raise AssertionError(url)

    monkeypatch.setattr(ctx, "fetch_json", fake_fetch)
    ctx._cache.clear()

    # Erzincan içinde bir konum
    body = client.get("/api/context", params={"lat": 39.74, "lon": 39.50}).json()
    o = body["oneri"]
    assert o["saat"] == saat and o["haftanin_gunu"] == now.weekday() and o["ay"] == now.month
    assert o["sicaklik_c"] == -4.2
    # Yağış alanı ihtimal değil şiddettir: 1.0 mm/saat / 2.5 = 0.4
    assert o["yagis_orani"] == 0.4 and o["yagis_ihtimali"] == 70
    assert body["hava_konumu"]["kaynak"] == "cihaz"
    # Önümüzdeki 7 günün 07-22 saatleri; seçilen gün/saat için tahmin bulunabilir
    fc = body["hava_tahmini"]
    assert fc[0]["tarih"] == days[0] and fc[0]["saat"] == 7 and all(7 <= x["saat"] <= 22 for x in fc)
    now_slot = next(x for x in fc if x["tarih"] == days[0] and x["saat"] == saat)
    assert now_slot["sicaklik_c"] == -4.2
    assert {x["haftanin_gunu"] for x in fc} == set(range(7)) or len(fc) > 90
    later = next(x for x in fc if x["tarih"] == days[1] and x["saat"] == 8)
    assert later["sicaklik_c"] == 5.0 and later["yagis_orani"] == 0.0

    # Erzincan'dan uzak konum (İstanbul): hava Erzincan için alınır
    body = client.get("/api/context", params={"lat": 41.01, "lon": 28.97}).json()
    assert body["hava_konumu"]["kaynak"] == "varsayilan"
    assert "39.7500" in calls[-1] or "39.75" in calls[-1]

    # Konumsuz istek: varsayılan konum
    assert client.get("/api/context").json()["konum"]["kaynak"] == "varsayilan"
    assert client.get("/api/context", params={"lat": 39.7}).status_code == 422

    # Dış servis hatası -> hava boş, tatil sabit listeden
    ctx._cache.clear()
    monkeypatch.setattr(ctx, "fetch_json", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    r = client.get("/api/context").json()
    assert r["oneri"]["sicaklik_c"] is None and r["hava_tahmini"] == [] and "sabit" in r["kaynaklar"]["resmi_tatil"]


def test_rain_intensity_mapping():
    from hackathon.api.context import rain_intensity

    assert rain_intensity(0) == 0.0
    assert rain_intensity(0.05) == 0.05      # çiseleme: en düşük şiddet
    assert rain_intensity(1.0) == 0.4
    assert rain_intensity(10.0) == 1.0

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


def test_default_admin_password(client):
    r = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert r.status_code == 200 and r.json()["auth_enabled"] is True
    assert client.post("/api/auth/login", json={"username": "admin", "password": "admin"}).status_code == 401
    assert client.post("/api/drift/reset", headers={"Authorization": ""}).status_code == 401


def test_fleet_cap_and_consistent_loads(client):
    body = client.post("/api/optimize/day", json={**SCENARIO, "hat_id": "14A", "start_hour": 7, "end_hour": 22}).json()
    for h in body["hourly_plan"]:
        # Önerilen sefer sayısı filonun saatlik kapasitesini aşamaz
        assert h["ai_trips"] <= max(h["baseline_trips"], h["max_trips_per_hour"])
        # Ek sefer yalnızca kapasite aşımında veya konfor sınırı belirgin aşıldığında
        if h["extra_trips"]:
            assert h["baseline_peak_bus_load"] >= 58 + 10  # alan 0.1 hassasiyetle yuvarlanır
        # Optimizer ile doluluk hesabı aynı en kalabalık sefer yükünü vermeli
        occ = client.post("/api/schedule/occupancy", json={**SCENARIO, "hat_id": "14A", "saat": h["saat"]}).json()
        assert abs(occ["baseline"]["busiest_peak_load"] - h["baseline_peak_bus_load"]) <= 1.0

    # Kayıtlı araç sayısı mevcut tarifeye bile yetmiyorsa (14A: 4 sefer x 130 dk -> 9 araç)
    # kayıt eksik kabul edilir ve varsayılan filo kullanılır
    ids = [client.post("/api/fleet", json={"plaka": f"24 TST {100 + i}", "hat_id": "14A", "arac_tipi": "standard"}).json()["id"] for i in range(3)]
    r = client.post("/api/optimize/hour", json={**SCENARIO, "hat_id": "14A", "saat": 8, "include_shap": False}).json()
    assert r["fleet_source"] == "varsayilan" and r["fleet_registered"] == 3 and r["fleet_size"] == 12

    # Yeterli kayıt varsa kayıtlı sayı kullanılır
    ids += [client.post("/api/fleet", json={"plaka": f"24 TST {200 + i}", "hat_id": "14A", "arac_tipi": "standard"}).json()["id"] for i in range(11)]
    r = client.post("/api/optimize/hour", json={**SCENARIO, "hat_id": "14A", "saat": 8, "include_shap": False}).json()
    assert r["fleet_source"] == "kayit" and r["fleet_size"] == 14 and r["max_trips_per_hour"] == 14 * 60 // 130

    # Bakımdaki araçlar sayılmaz
    client.patch(f"/api/fleet/{ids[-1]}", json={"durum": "bakimda"})
    r = client.post("/api/optimize/hour", json={**SCENARIO, "hat_id": "14A", "saat": 8, "include_shap": False}).json()
    assert r["fleet_size"] == 13
    for i in ids:
        client.delete(f"/api/fleet/{i}")


def test_route_map(client):
    import pandas as pd

    m = client.get("/api/map").json()
    has_coords = {"enlem", "boylam"} <= set(pd.read_csv("data/duraklar_14ab.csv").columns)
    assert m["temsili"] is (not has_coords)  # CSV'de koordinat yoksa temsili konumlar
    ids = {s["durak_id"] for s in m["stops"]}
    assert ids == {f"D{i:02d}" for i in range(1, 21)}
    for s in m["stops"]:
        assert 39.6 < s["lat"] < 39.9 and 39.2 < s["lon"] < 39.7 and s["hatlar"]
    assert m["routes"]["14A"][0] == "D01" and len(m["routes"]["14B"]) == 11


def test_map_shelter_and_arrival_times(client):
    m = client.get("/api/map").json()
    assert all(isinstance(s["kapali_durak"], bool) for s in m["stops"])
    assert m["kapali_temsili"] is True and any(s["kapali_durak"] for s in m["stops"])
    for hat, order in m["routes"].items():
        for yon, seq in (("donus", order), ("gidis", order[::-1])):
            t = [m["varis_dk"][hat][yon][sid] for sid in seq]
            assert t[0] == 0 and t == sorted(t)                      # hattın başından sona artan
            assert abs(t[-1] - m["tek_yon_dk"][hat]) < 0.2           # son durak = tek yön süresi
    assert m["tek_yon_dk"]["14B"] == round(16.5 / 18 * 60, 1)
    assert m["yuruyus_dk"]["D09"]["D10"] == m["yuruyus_dk"]["D10"]["D09"] > 0
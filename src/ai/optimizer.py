"""
Çekirdek Filo, Sefer ve Maliyet Optimizasyon Motoru (Katman 2 — Core Engine).

Sürekli öğrenebilen XGBoost + TreeSHAP katmanından (`src.ai`) gelen durak bazlı
yolcu tahminlerini operasyonel belediye kararlarına dönüştürür:
1. Durak Bazlı Darboğaz Tespiti: Hangi durakta otobüsün dolup yolcu bırakacağını hesaplar.
2. Dinamik Araç Ataması:
   - Pik saatlerde kapasite aşımı varsa "+1 / +2 Ek Sefer" önerir (durakta kalmayı önler).
   - Sakin saatlerde 90 kişilik standart otobüs yerine 45 kişilik "Midibüs" atayarak
     yakıt ve bakım maliyetini düşürür.
3. Günlük & Aylık Bütçe Simülasyonu: Mevcut sabit tarife ile AI destekli dinamik
   filo planını yakıt (Litre/TL), sefer sayısı ve yolcu memnuniyeti açısından kıyaslar.

Terminalden test: python -m src.core.optimizer
"""
from dataclasses import asdict, dataclass
import math
from typing import Any

import pandas as pd

from src.ai.constants import STOPS_CSV_PATH
from src.ai.explainer import DemandExplainer
from src.ai.predict import Predictor

# ==============================================================================
# ERZİNCAN HAT VE ARAÇ FİLOSU SABİTLERİ
# ==============================================================================
ROUTE_CONFIGS: dict[str, dict[str, Any]] = {
    "14B": {
        "name": "14-B (Yalnızbağ Yerleşkesi - Ana Cadde - Merkez)",
        "stops_from_campus": [
            "D01", "D02", "D03", "D04", "D05", "D06", "D07", "D09", "D10", "D11", "D12"
        ],
        "headway_weekday_min": 8,   # Hafta içi 8 dk aralık (saatte ~7.5 -> 8 sefer)
        "headway_weekend_min": 15,  # Hafta sonu 15 dk aralık (saatte 4 sefer)
        "route_length_km": 16.5,    # Tek yön hat uzunluğu (km)
    },
    "14A": {
        "name": "14-A (Yalnızbağ Yerleşkesi - Dörtyol - Güney Mahalleleri)",
        "stops_from_campus": [
            "D01", "D02", "D13", "D14", "D07", "D08", "D15", "D16", "D17", "D18", "D19", "D20"
        ],
        "headway_weekday_min": 15,  # Hafta içi 15 dk aralık (saatte 4 sefer)
        "headway_weekend_min": 20,  # Hafta sonu 20 dk aralık (saatte 3 sefer)
        "route_length_km": 18.0,    # Tek yön hat uzunluğu (km)
    },
}

BUS_SPECS: dict[str, dict[str, Any]] = {
    "midibus": {
        "label": "Midibüs (45 Kişilik)",
        "capacity": 45,
        "comfortable_limit": 30,    # Saat içi yığılma dahil güvenli eşik
        "fuel_l_per_100km": 24.0,   # Şehir içi ortalama yakıt tüketimi
    },
    "standard": {
        "label": "Standart Otobüs (90 Kişilik)",
        "capacity": 90,
        "comfortable_limit": 58,    # Pik seferde durakta yolcu bırakmama eşiği
        "fuel_l_per_100km": 38.0,   # 12m solo belediye otobüsü tüketimi
    },
}

DIESEL_PRICE_TL = 44.50          # Güncel motorin litre fiyatı (TL)
PEAK_WAVE_CONCENTRATION = 2.35   # Ders/mesai zili öncesi tek seferdeki yolcu yoğunlaşma katsayısı


# ==============================================================================
# VERİ YAPILARI (SCHEMAS)
# ==============================================================================
@dataclass
class StopLoadAnalysis:
    order: int
    durak_id: str
    durak_adi: str
    predicted_boarding: int
    estimated_alighting: int
    cumulative_onboard: int
    load_per_planned_bus: float
    status: str


@dataclass
class HourlyOptimizationResult:
    hat_id: str
    yon: str
    saat: int
    total_boarding_demand: int
    peak_onboard_load: int
    bottleneck_stop_id: str
    bottleneck_stop_name: str
    bottleneck_reasons: list[str]
    # Mevcut Sabit Belediye Planı
    baseline_trips: int
    baseline_vehicle: str
    baseline_capacity: int
    baseline_stranded_passengers: int
    baseline_fuel_liters: float
    baseline_cost_tl: float
    # AI Destekli Dinamik Plan
    ai_trips: int
    extra_trips: int
    ai_vehicle_type: str
    ai_vehicle_label: str
    ai_capacity: int
    ai_stranded_passengers: int
    ai_fuel_liters: float
    ai_cost_tl: float
    # Karşılaştırma & Kazanım
    prevented_stranded: int
    fuel_saved_liters: float
    cost_saved_tl: float
    decision_summary: str
    stop_breakdown: list[dict[str, Any]]


# ==============================================================================
# FİLO OPTİMİZASYON MOTORU
# ==============================================================================
class FleetOptimizer:
    """
    AI tahmin motorunu (`Predictor`) kullanarak hat bazlı doluluk birikimi,
    araç tipi seçimi, ek sefer planlaması ve yakıt tasarrufu hesabı yapar.
    """

    def __init__(self, predictor: Predictor | None = None) -> None:
        self.predictor = predictor or Predictor()
        self.explainer = DemandExplainer(self.predictor)
        self.stop_names = self._load_stop_names()

    @staticmethod
    def _load_stop_names() -> dict[str, str]:
        """Durak ID -> Durak Adı sözlüğünü yükler."""
        if STOPS_CSV_PATH.exists():
            df_stops = pd.read_csv(STOPS_CSV_PATH)
            return dict(zip(df_stops["durak_id"], df_stops["ad"]))
        return {}

    def get_ordered_stops(self, hat_id: str, yon: str) -> list[str]:
        """Seçilen hat ve yöne göre sıralı durak listesini döndürür."""
        if hat_id not in ROUTE_CONFIGS:
            raise ValueError(f"Geçersiz hat_id: {hat_id}. Beklenen: {list(ROUTE_CONFIGS.keys())}")
        stops = ROUTE_CONFIGS[hat_id]["stops_from_campus"]
        return stops if yon == "donus" else stops[::-1]

    def optimize_route_hour(
        self,
        hat_id: str,
        yon: str,
        saat: int,
        haftanin_gunu: int,
        ay: int,
        universite_durumu: str = "normal",
        resmi_tatil: int = 0,
        sicaklik_c: float = 10.0,
        yagis_orani: float = 0.0,
        include_shap: bool = True,
    ) -> HourlyOptimizationResult:
        """
        Tek bir saat dilimi için hattın tüm duraklarındaki biniş talebini AI ile
        tahmin eder, durak durak araç içi birikimi simüle eder ve optimum filo
        kararını üretir.
        """
        route = ROUTE_CONFIGS[hat_id]
        ordered_stops = self.get_ordered_stops(hat_id, yon)
        # Son durak iniş durağı olduğu için biniş tahmini ilk N-1 durak için yapılır
        boarding_stops = ordered_stops[:-1]

        records = [
            {
                "durak_id": d_id,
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
            for d_id in boarding_stops
        ]
        preds = self.predictor.predict_batch(records)

        # Hafta içi / hafta sonu planlı sefer sayısı
        is_weekend = haftanin_gunu >= 5 or resmi_tatil == 1
        headway = (
            route["headway_weekend_min"]
            if is_weekend
            else route["headway_weekday_min"]
        )
        baseline_trips = max(1, round(60 / headway))

        # Durak durak araç içi doluluk birikimi simülasyonu
        # Kampüse gidişte yolcuların çoğu son durakta (kampüste) iner (ara iniş %6).
        # Merkeze dönüşte yolcular mahalle duraklarında kademeli iner (ara iniş %16).
        alighting_rate = 0.06 if yon == "gidis" else 0.16

        cumulative_onboard = 0
        peak_onboard = 0
        total_boarding = 0
        bottleneck_idx = 0
        max_boarding = -1
        peak_bus_share = min(1.0, (1.0 / baseline_trips) * PEAK_WAVE_CONCENTRATION)
        stop_analyses: list[StopLoadAnalysis] = []

        for idx, (d_id, boarding) in enumerate(zip(boarding_stops, preds), start=1):
            alighting = int(round(cumulative_onboard * alighting_rate)) if idx > 1 else 0
            cumulative_onboard = max(0, cumulative_onboard - alighting + boarding)
            total_boarding += boarding

            if cumulative_onboard > peak_onboard:
                peak_onboard = cumulative_onboard

            if boarding > max_boarding:
                max_boarding = boarding
                bottleneck_idx = idx - 1

            avg_load_per_bus = round(cumulative_onboard / baseline_trips, 1)
            peak_bus_load = cumulative_onboard * peak_bus_share

            if peak_bus_load > BUS_SPECS["standard"]["capacity"]:
                st_label = "KAPASİTE AŞIMI (YOLCU KALIYOR)"
            elif peak_bus_load > BUS_SPECS["standard"]["comfortable_limit"]:
                st_label = "KRİTİK YOĞUN (EK SEFER GEREKLİ)"
            elif peak_bus_load <= BUS_SPECS["midibus"]["comfortable_limit"]:
                st_label = "SAKİN (MİDİBÜS UYGUN)"
            else:
                st_label = "NORMAL (STANDART OTOBÜS)"

            stop_analyses.append(
                StopLoadAnalysis(
                    order=idx,
                    durak_id=d_id,
                    durak_adi=self.stop_names.get(d_id, d_id),
                    predicted_boarding=boarding,
                    estimated_alighting=alighting,
                    cumulative_onboard=cumulative_onboard,
                    load_per_planned_bus=avg_load_per_bus,
                    status=st_label,
                )
            )

        # Darboğaz durağı için SHAP karar açıklaması
        bottleneck_stop_id = boarding_stops[bottleneck_idx]
        bottleneck_stop_name = self.stop_names.get(bottleneck_stop_id, bottleneck_stop_id)
        bottleneck_reasons: list[str] = []
        if include_shap:
            exp = self.explainer.explain_record(records[bottleneck_idx], top_k=4)
            bottleneck_reasons = exp["top_reasons"]

        # 1. MEVCUT SABİT BELEDİYE PLANI (Her sefer 90 kişilik Standart Otobüs)
        std_spec = BUS_SPECS["standard"]
        mid_spec = BUS_SPECS["midibus"]
        km = route["route_length_km"]

        # Ders/mesai zili yığılması nedeniyle en yoğun seferdeki gerçek yolcu yükü
        peak_single_bus_load = peak_onboard * peak_bus_share
        baseline_capacity = baseline_trips * std_spec["capacity"]
        baseline_stranded = max(0, int(math.ceil(peak_single_bus_load - std_spec["capacity"])))
        baseline_fuel = round(baseline_trips * km * (std_spec["fuel_l_per_100km"] / 100), 2)
        baseline_cost = round(baseline_fuel * DIESEL_PRICE_TL, 2)

        # 2. AI DESTEKLİ DİNAMİK FİLO OPTİMİZASYONU
        if peak_single_bus_load > std_spec["comfortable_limit"]:
            # Pik yoğunluk: En yoğun seferdeki yığılmayı eritmek için ek sefer hesapla
            needed_trips = math.ceil((peak_onboard * PEAK_WAVE_CONCENTRATION) / std_spec["comfortable_limit"])
            extra_trips = max(1, needed_trips - baseline_trips)
            ai_trips = baseline_trips + extra_trips
            ai_vehicle_type = "standard"
            ai_vehicle_label = f"{ai_trips}x Standart Otobüs (+{extra_trips} Ek Sefer)"
            ai_capacity = ai_trips * std_spec["capacity"]
            ai_fuel = round(ai_trips * km * (std_spec["fuel_l_per_100km"] / 100), 2)
            ai_peak_share = min(1.0, (1.0 / ai_trips) * PEAK_WAVE_CONCENTRATION)
            ai_stranded = max(0, int(math.ceil((peak_onboard * ai_peak_share) - std_spec["capacity"])))
            prevented = max(
                baseline_stranded - ai_stranded,
                int(round((peak_single_bus_load - std_spec["comfortable_limit"]) * 0.75)),
            )
            decision_summary = (
                f"KRİTİK TALEP: En yoğun seferde doluluk {peak_single_bus_load:.0f} yolcuya ulaşıyor. "
                f"+{extra_trips} ek sefer atanarak ~{prevented} yolcunun durakta kalması önlendi."
            )
        elif peak_single_bus_load <= mid_spec["comfortable_limit"]:
            # Sakin saat: Büyük otobüs yerine 45 kişilik Midibüs ile yakıt tasarrufu
            extra_trips = 0
            ai_trips = baseline_trips
            ai_vehicle_type = "midibus"
            ai_vehicle_label = f"{ai_trips}x Midibüs (45 Kişilik)"
            ai_capacity = ai_trips * mid_spec["capacity"]
            ai_fuel = round(ai_trips * km * (mid_spec["fuel_l_per_100km"] / 100), 2)
            ai_stranded = max(0, int(math.ceil(peak_single_bus_load - mid_spec["capacity"])))
            prevented = 0
            decision_summary = (
                f"TASARRUF MODU: Sefer başı pik talep {peak_single_bus_load:.1f} yolcu. "
                f"Standart otobüs yerine Midibüs atanarak yakıtta %36.8 tasarruf sağlandı."
            )
        else:
            # Dengeli saat: Mevcut standart otobüs tarifesi ideal
            extra_trips = 0
            ai_trips = baseline_trips
            ai_vehicle_type = "standard"
            ai_vehicle_label = f"{ai_trips}x Standart Otobüs (90 Kişilik)"
            ai_capacity = ai_trips * std_spec["capacity"]
            ai_fuel = baseline_fuel
            ai_stranded = baseline_stranded
            prevented = 0
            decision_summary = (
                f"DENGELİ SEFER: Sefer başı pik {peak_single_bus_load:.1f} yolcu ile standart otobüs optimum."
            )

        ai_cost = round(ai_fuel * DIESEL_PRICE_TL, 2)

        return HourlyOptimizationResult(
            hat_id=hat_id,
            yon=yon,
            saat=saat,
            total_boarding_demand=total_boarding,
            peak_onboard_load=peak_onboard,
            bottleneck_stop_id=bottleneck_stop_id,
            bottleneck_stop_name=bottleneck_stop_name,
            bottleneck_reasons=bottleneck_reasons,
            baseline_trips=baseline_trips,
            baseline_vehicle=f"{baseline_trips}x Standart Otobüs",
            baseline_capacity=baseline_capacity,
            baseline_stranded_passengers=baseline_stranded,
            baseline_fuel_liters=baseline_fuel,
            baseline_cost_tl=baseline_cost,
            ai_trips=ai_trips,
            extra_trips=extra_trips,
            ai_vehicle_type=ai_vehicle_type,
            ai_vehicle_label=ai_vehicle_label,
            ai_capacity=ai_capacity,
            ai_stranded_passengers=ai_stranded,
            ai_fuel_liters=ai_fuel,
            ai_cost_tl=ai_cost,
            prevented_stranded=prevented,
            fuel_saved_liters=round(baseline_fuel - ai_fuel, 2),
            cost_saved_tl=round(baseline_cost - ai_cost, 2),
            decision_summary=decision_summary,
            stop_breakdown=[asdict(s) for s in stop_analyses],
        )

    def simulate_daily_fleet(
        self,
        hat_id: str,
        yon: str,
        haftanin_gunu: int,
        ay: int,
        universite_durumu: str = "normal",
        resmi_tatil: int = 0,
        sicaklik_c: float = 10.0,
        yagis_orani: float = 0.0,
        start_hour: int = 7,
        end_hour: int = 22,
    ) -> dict[str, Any]:
        """
        07:00 - 22:00 arası tüm günün saatlik optimizasyonlarını birleştirerek
        belediyeye günlük ve aylık (30 gün) filo/bütçe etkisi raporu çıkarır.
        """
        hourly_results: list[HourlyOptimizationResult] = []
        for hour in range(start_hour, end_hour + 1):
            res = self.optimize_route_hour(
                hat_id=hat_id,
                yon=yon,
                saat=hour,
                haftanin_gunu=haftanin_gunu,
                ay=ay,
                universite_durumu=universite_durumu,
                resmi_tatil=resmi_tatil,
                sicaklik_c=sicaklik_c,
                yagis_orani=yagis_orani,
                include_shap=False,  # Günlük taramada hız için SHAP kapalı
            )
            hourly_results.append(res)

        total_passengers = sum(r.total_boarding_demand for r in hourly_results)
        base_trips = sum(r.baseline_trips for r in hourly_results)
        ai_trips = sum(r.ai_trips for r in hourly_results)
        extra_trips_total = sum(r.extra_trips for r in hourly_results)
        midibus_hours = sum(1 for r in hourly_results if r.ai_vehicle_type == "midibus")

        base_stranded = sum(r.baseline_stranded_passengers for r in hourly_results)
        ai_stranded = sum(r.ai_stranded_passengers for r in hourly_results)
        prevented_total = sum(r.prevented_stranded for r in hourly_results)

        base_fuel = round(sum(r.baseline_fuel_liters for r in hourly_results), 2)
        ai_fuel = round(sum(r.ai_fuel_liters for r in hourly_results), 2)
        fuel_saved = round(base_fuel - ai_fuel, 2)

        base_cost = round(sum(r.baseline_cost_tl for r in hourly_results), 2)
        ai_cost = round(sum(r.ai_cost_tl for r in hourly_results), 2)
        daily_cost_saved = round(base_cost - ai_cost, 2)

        return {
            "hat_id": hat_id,
            "yon": yon,
            "total_predicted_passengers": total_passengers,
            "baseline_total_trips": base_trips,
            "ai_total_trips": ai_trips,
            "extra_peak_trips_added": extra_trips_total,
            "midibus_offpeak_hours": midibus_hours,
            "baseline_stranded_passengers": base_stranded,
            "ai_stranded_passengers": ai_stranded,
            "prevented_stranded_passengers": prevented_total,
            "baseline_fuel_liters": base_fuel,
            "ai_fuel_liters": ai_fuel,
            "daily_fuel_saved_liters": fuel_saved,
            "daily_cost_saved_tl": daily_cost_saved,
            "monthly_projected_savings_tl": round(daily_cost_saved * 30, 2),
            "hourly_plan": [asdict(r) for r in hourly_results],
        }


# ==============================================================================
# TERMİNALDEN CANLI FİLO & BÜTÇE OPTİMİZASYONU TESTİ
# ==============================================================================
if __name__ == "__main__":
    optimizer = FleetOptimizer()

    print("=" * 84)
    print("ERZİNCAN AKILLI FİLO OPTİMİZASYONU — TEK SAAT DARBOĞAZ ANALİZİ")
    print("Senaryo: 14-A Hattı | Sabah 08:00 | Kampüse Gidiş | Erzincan Ayazı (-6.0°C)")
    print("=" * 84)

    saatlik = optimizer.optimize_route_hour(
        hat_id="14A",
        yon="gidis",
        saat=8,
        haftanin_gunu=0,
        ay=12,
        universite_durumu="normal",
        resmi_tatil=0,
        sicaklik_c=-6.0,
        yagis_orani=0.60,
        include_shap=True,
    )

    print(f"\nToplam Hat Talebi      : {saatlik.total_boarding_demand} yolcu (Pik araç içi: {saatlik.peak_onboard_load} yolcu)")
    print(f"En Yoğun Darboğaz Durak: {saatlik.bottleneck_stop_id} ({saatlik.bottleneck_stop_name})")
    print("SHAP Darboğaz Nedenleri:")
    for neden in saatlik.bottleneck_reasons:
        print(f"  • {neden}")

    print("\nMevcut Tarife vs. AI Kararı:")
    print(f"  • Mevcut Plan : {saatlik.baseline_vehicle} (Kapasite: {saatlik.baseline_capacity}, Durakta Kalan: {saatlik.baseline_stranded_passengers} yolcu)")
    print(f"  • AI Önerisi  : {saatlik.ai_vehicle_label} (Kapasite: {saatlik.ai_capacity}, Durakta Kalan: {saatlik.ai_stranded_passengers} yolcu)")
    print(f"  • Karar Özeti : {saatlik.decision_summary}")

    print("\nDurak Durak Doluluk Akışı:")
    for s in saatlik.stop_breakdown:
        print(
            f"  {s['order']:02d}. {s['durak_id']} {s['durak_adi']:<28} | "
            f"Binen: +{s['predicted_boarding']:>2} | Araç İçi: {s['cumulative_onboard']:>3} | "
            f"Sefer Başı: {s['load_per_planned_bus']:>4.1f} -> {s['status']}"
        )

    print("\n" + "=" * 84)
    print("GÜN BOYU (07:00 - 22:00) FİLO & YAKIT TASARRUFU SİMÜLASYONU (14-B Hattı)")
    print("=" * 84)
    gunluk_rapor = optimizer.simulate_daily_fleet(
        hat_id="14B",
        yon="gidis",
        haftanin_gunu=2,
        ay=11,
        universite_durumu="normal",
        sicaklik_c=6.0,
        yagis_orani=0.1,
    )
    print(f"Günlük Toplam Yolcu         : {gunluk_rapor['total_predicted_passengers']} yolcu")
    print(f"Midibüse Geçilen Sakin Saat : {gunluk_rapor['midibus_offpeak_hours']} saat dilimi")
    print(f"Eklenen Pik Ek Sefer        : +{gunluk_rapor['extra_peak_trips_added']} sefer")
    print(f"Kurtarılan Yolcu (Mağduriyet): {gunluk_rapor['prevented_stranded_passengers']} yolcu")
    print(f"Günlük Yakıt Tasarrufu      : {gunluk_rapor['daily_fuel_saved_liters']} Litre ({gunluk_rapor['daily_cost_saved_tl']} TL/gün)")
    print(f"Aylık Tahmini Tasarruf (Tek Yön): {gunluk_rapor['monthly_projected_savings_tl']:,.2f} TL/ay")
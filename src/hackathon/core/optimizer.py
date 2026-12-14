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

from hackathon.ai.constants import STOPS_CSV_PATH
from hackathon.ai.explainer import DemandExplainer
from hackathon.ai.predict import Predictor
from typing import Callable

from .constants import *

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
    peak_bus_load: float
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
    baseline_overcrowded_passengers: int
    baseline_fuel_liters: float
    baseline_cost_tl: float
    # AI Destekli Dinamik Plan
    ai_trips: int
    extra_trips: int
    ai_vehicle_type: str
    ai_vehicle_label: str
    ai_capacity: int
    ai_stranded_passengers: int
    ai_overcrowded_passengers: int
    ai_fuel_liters: float
    ai_cost_tl: float
    # En kalabalık seferin yükü (saat içi geliş eğrisine göre) ve filo sınırı
    baseline_peak_bus_load: float
    ai_peak_bus_load: float
    fleet_size: int
    cycle_time_min: int
    max_trips_per_hour: int
    fleet_limited: bool
    ai_departure_minutes: list[int]
    fleet_source: str              # "kayit" (Otobüsler sekmesi) | "varsayilan"
    fleet_registered: int | None   # Kayıtlı ve bakımda olmayan araç sayısı
    # Karşılaştırma & Kazanım
    prevented_stranded: int
    prevented_overcrowding: int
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

    def __init__(
        self,
        predictor: Predictor | None = None,
        fleet_provider: Callable[[str], int | None] | None = None,
    ) -> None:
        self.predictor = predictor or Predictor()
        # Hat için kullanılabilir araç sayısını döndürür (ör. veritabanından); None -> varsayılan
        self.fleet_provider = fleet_provider
        self._share_cache: dict[tuple[int, ...], float] = {}
        self._dep_cache: dict[int, list[int]] = {}
        self.explainer = DemandExplainer(self.predictor)
        self.stop_names = self._load_stop_names()

    @staticmethod
    def _load_stop_names() -> dict[str, str]:
        """Durak ID -> Durak Adı sözlüğünü yükler."""
        if STOPS_CSV_PATH.exists():
            df_stops = pd.read_csv(STOPS_CSV_PATH)
            return dict(zip(df_stops["durak_id"], df_stops["ad"]))
        return {}

    # ------------------------------------------------------------------
    # Saat içi geliş eğrisi ve filo kapasitesi
    # ------------------------------------------------------------------
    def peak_trip_share(self, num_trips: int, departures: list[int] | None = None) -> float:
        """
        Saatlik talebin en kalabalık sefere düşen payı. Ders/mesai zili dalgası
        ("surge" geliş eğrisi) ile hesaplanır; /api/schedule/occupancy ile aynı modeldir.
        """
        from .scheduler import DynamicHeadwayScheduler  # döngüsel içe aktarmayı önlemek için

        deps = departures or [int(round(60.0 * k / num_trips)) for k in range(num_trips)]
        key = tuple(deps)
        if key not in self._share_cache:
            shares = DynamicHeadwayScheduler().plan_metrics(deps, "surge")["shares"]
            self._share_cache[key] = max(shares)
        return self._share_cache[key]

    def optimized_departures(self, num_trips: int) -> list[int]:
        """
        Önerilen planın kalkış dakikaları: saat içi geliş eğrisine göre kaydırılmış
        (bekleme süresi ve seferler arası yük farkı en aza indirilmiş) dakikalar.
        Talep ölçeğinden bağımsız olduğu için sefer sayısına göre önbelleğe alınır.
        """
        from .scheduler import DynamicHeadwayScheduler

        if num_trips not in self._dep_cache:
            sch = DynamicHeadwayScheduler()
            spec = BUS_SPECS["standard"]
            grid_t, mids, bins, cum = sch._build_arrival_grid(100.0, "surge")
            self._dep_cache[num_trips] = sch._optimize_departures(
                num_trips, grid_t, mids, bins, cum, 100.0,
                int(spec["capacity"]), int(spec["comfortable_limit"]),
            )
        return list(self._dep_cache[num_trips])

    def planned_peak_share(self, num_trips: int) -> float:
        """Önerilen planda (kaydırılmış dakikalarla) en kalabalık seferin talep payı."""
        return self.peak_trip_share(num_trips, self.optimized_departures(num_trips))

    @staticmethod
    def cycle_time_min(hat_id: str) -> int:
        route = ROUTE_CONFIGS[hat_id]
        return int(math.ceil(2 * route["route_length_km"] / AVG_SPEED_KMH * 60 + LAYOVER_MIN))

    def registered_fleet(self, hat_id: str) -> int | None:
        if self.fleet_provider is None:
            return None
        try:
            n = self.fleet_provider(hat_id)
        except Exception:
            return None
        return int(n) if n else None

    def fleet_size(self, hat_id: str, baseline_trips: int | None = None) -> tuple[int, str, int | None]:
        """
        (araç sayısı, kaynak, kayıtlı sayı). Kayıtlı araçlar mevcut tarifeyi çalıştırmaya
        bile yetmiyorsa kayıt eksik kabul edilir ve hattın varsayılan filosu kullanılır.
        """
        default = int(ROUTE_CONFIGS[hat_id]["fleet_size"])
        registered = self.registered_fleet(hat_id)
        if registered is None:
            return default, "varsayilan", None
        if baseline_trips is not None:
            required = math.ceil(baseline_trips * self.cycle_time_min(hat_id) / 60)
            if registered < required:
                return max(default, required), "varsayilan", registered
        return registered, "kayit", registered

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
        peak_bus_share = self.peak_trip_share(baseline_trips)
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
                    peak_bus_load=round(peak_bus_load, 1),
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
        baseline_overcrowded = max(0, int(math.ceil(peak_single_bus_load - std_spec["comfortable_limit"])))
        baseline_fuel = round(baseline_trips * km * (std_spec["fuel_l_per_100km"] / 100), 2)
        baseline_cost = round(baseline_fuel * DIESEL_PRICE_TL, 2)

        # 2. ÖNERİLEN PLAN (filo kapasitesi ve konfor eşiği dahilinde)
        fleet, fleet_source, fleet_registered = self.fleet_size(hat_id, baseline_trips)
        cycle = self.cycle_time_min(hat_id)
        max_trips = max(baseline_trips, int(fleet * 60 // cycle))
        comfort = std_spec["comfortable_limit"]
        needs_more = (
            peak_single_bus_load > std_spec["capacity"]
            or peak_single_bus_load > comfort + EXTRA_TRIP_MIN_EXCESS
        )
        fleet_limited = False

        if needs_more:
            ai_trips = baseline_trips
            # Önce yalnızca kalkış dakikalarını kaydırmak yetiyor mu? Yetmiyorsa filo
            # sınırına kadar, konfor sınırını sağlayan en az sayıda ek sefer eklenir.
            if peak_onboard * self.planned_peak_share(baseline_trips) > comfort:
                for n in range(baseline_trips + 1, max_trips + 1):
                    ai_trips = n
                    if peak_onboard * self.planned_peak_share(n) <= comfort:
                        break
            extra_trips = ai_trips - baseline_trips
            ai_peak_bus_load = peak_onboard * self.planned_peak_share(ai_trips)
            fleet_limited = ai_peak_bus_load > comfort
            ai_vehicle_type = "standard"
            ai_vehicle_label = (
                f"{ai_trips}x Standart Otobüs (+{extra_trips} Ek Sefer)" if extra_trips
                else f"{ai_trips}x Standart Otobüs"
            )
            ai_capacity = ai_trips * std_spec["capacity"]
            ai_fuel = round(ai_trips * km * (std_spec["fuel_l_per_100km"] / 100), 2)
            ai_stranded = max(0, int(math.ceil(ai_peak_bus_load - std_spec["capacity"])))
            ai_overcrowded = max(0, int(math.ceil(ai_peak_bus_load - comfort)))
            prevented_stranded = max(0, baseline_stranded - ai_stranded)
            prevented_overcrowding = max(0, baseline_overcrowded - ai_overcrowded)
            if not extra_trips and not fleet_limited:
                decision_summary = (
                    f"Yoğun saat: kalkış dakikaları yolcu yoğunluğuna göre kaydırılarak en kalabalık sefer "
                    f"{peak_single_bus_load:.0f} → {ai_peak_bus_load:.0f} yolcuya iner; ek sefer gerekmez."
                )
            elif extra_trips and not fleet_limited:
                decision_summary = (
                    f"Yoğun saat: {extra_trips} ek sefer önerilir. En kalabalık sefer "
                    f"{peak_single_bus_load:.0f} → {ai_peak_bus_load:.0f} yolcu."
                )
            elif extra_trips:
                decision_summary = (
                    f"Yoğun saat: filo ({fleet} araç) en fazla {extra_trips} ek sefere yetiyor. "
                    f"En kalabalık sefer {peak_single_bus_load:.0f} → {ai_peak_bus_load:.0f} yolcu; "
                    f"konfor sınırı ({comfort}) aşılmaya devam ediyor."
                )
            else:
                decision_summary = (
                    f"Yoğun saat: filoda ({fleet} araç, {cycle} dk tur süresi) ek sefer için boş araç yok. "
                    f"Kalkış dakikaları kaydırılarak en kalabalık sefer {peak_single_bus_load:.0f} → "
                    f"{ai_peak_bus_load:.0f} yolcuya iner; konfor sınırı ({comfort}) yine de aşılıyor."
                )
        elif peak_single_bus_load <= mid_spec["comfortable_limit"]:
            # Düşük talep: midibüs yeterli
            extra_trips = 0
            ai_trips = baseline_trips
            ai_peak_bus_load = peak_onboard * self.planned_peak_share(ai_trips)
            ai_vehicle_type = "midibus"
            ai_vehicle_label = f"{ai_trips}x Midibüs (45 Kişilik)"
            ai_capacity = ai_trips * mid_spec["capacity"]
            ai_fuel = round(ai_trips * km * (mid_spec["fuel_l_per_100km"] / 100), 2)
            ai_stranded = max(0, int(math.ceil(ai_peak_bus_load - mid_spec["capacity"])))
            ai_overcrowded = max(0, int(math.ceil(ai_peak_bus_load - mid_spec["comfortable_limit"])))
            prevented_stranded = 0
            prevented_overcrowding = 0
            saving = (1 - mid_spec["fuel_l_per_100km"] / std_spec["fuel_l_per_100km"]) * 100
            decision_summary = (
                f"Düşük talep: en kalabalık sefer {peak_single_bus_load:.0f} yolcu; midibüs yeterli, "
                f"yakıtta %{saving:.0f} tasarruf."
            )
        else:
            # Mevcut standart otobüs tarifesi yeterli
            extra_trips = 0
            ai_trips = baseline_trips
            ai_peak_bus_load = peak_onboard * self.planned_peak_share(ai_trips)
            ai_vehicle_type = "standard"
            ai_vehicle_label = f"{ai_trips}x Standart Otobüs (90 Kişilik)"
            ai_capacity = ai_trips * std_spec["capacity"]
            ai_fuel = baseline_fuel
            ai_stranded = max(0, int(math.ceil(ai_peak_bus_load - std_spec["capacity"])))
            ai_overcrowded = max(0, int(math.ceil(ai_peak_bus_load - comfort)))
            prevented_stranded = max(0, baseline_stranded - ai_stranded)
            prevented_overcrowding = max(0, baseline_overcrowded - ai_overcrowded)
            decision_summary = (
                f"Sefer sayısı yeterli: en kalabalık sefer {peak_single_bus_load:.0f} yolcu"
                + (f"; kalkış dakikaları kaydırılarak {ai_peak_bus_load:.0f} yolcuya iner." if ai_peak_bus_load < peak_single_bus_load - 2 else ".")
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
            baseline_overcrowded_passengers=baseline_overcrowded,
            baseline_fuel_liters=baseline_fuel,
            baseline_cost_tl=baseline_cost,
            ai_trips=ai_trips,
            extra_trips=extra_trips,
            ai_vehicle_type=ai_vehicle_type,
            ai_vehicle_label=ai_vehicle_label,
            ai_capacity=ai_capacity,
            ai_stranded_passengers=ai_stranded,
            ai_overcrowded_passengers=ai_overcrowded,
            ai_fuel_liters=ai_fuel,
            ai_cost_tl=ai_cost,
            baseline_peak_bus_load=round(peak_single_bus_load, 1),
            ai_peak_bus_load=round(ai_peak_bus_load, 1),
            fleet_size=fleet,
            cycle_time_min=cycle,
            max_trips_per_hour=max_trips,
            fleet_limited=fleet_limited,
            ai_departure_minutes=self.optimized_departures(ai_trips),
            fleet_source=fleet_source,
            fleet_registered=fleet_registered,
            prevented_stranded=prevented_stranded,
            prevented_overcrowding=prevented_overcrowding,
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
                include_shap=False,
            )
            hourly_results.append(res)

        total_passengers = sum(r.total_boarding_demand for r in hourly_results)
        base_trips = sum(r.baseline_trips for r in hourly_results)
        ai_trips = sum(r.ai_trips for r in hourly_results)
        extra_trips_total = sum(r.extra_trips for r in hourly_results)
        midibus_hours = sum(1 for r in hourly_results if r.ai_vehicle_type == "midibus")
        fleet_limited_hours = [r.saat for r in hourly_results if r.fleet_limited]

        base_stranded = sum(r.baseline_stranded_passengers for r in hourly_results)
        ai_stranded = sum(r.ai_stranded_passengers for r in hourly_results)
        prevented_total = sum(r.prevented_stranded for r in hourly_results)
        prevented_overcrowding_total = sum(r.prevented_overcrowding for r in hourly_results)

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
            "fleet_limited_hours": fleet_limited_hours,
            "fleet_size": hourly_results[0].fleet_size if hourly_results else None,
            "fleet_source": hourly_results[0].fleet_source if hourly_results else None,
            "fleet_registered": hourly_results[0].fleet_registered if hourly_results else None,
            "max_trips_per_hour": hourly_results[0].max_trips_per_hour if hourly_results else None,
            "baseline_stranded_passengers": base_stranded,
            "ai_stranded_passengers": ai_stranded,
            "prevented_stranded_passengers": prevented_total,
            "prevented_overcrowded_passengers": prevented_overcrowding_total,
            "baseline_fuel_liters": base_fuel,
            "ai_fuel_liters": ai_fuel,
            "daily_fuel_saved_liters": fuel_saved,
            "daily_cost_saved_tl": daily_cost_saved,
            "monthly_projected_savings_tl": round(daily_cost_saved * 30, 2),
            "hourly_plan": [asdict(r) for r in hourly_results],
        }
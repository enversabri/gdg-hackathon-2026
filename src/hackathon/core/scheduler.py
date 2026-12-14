"""
Dinamik Kalkış Dakikası Optimizasyonu (Dynamic Headway Scheduler).

Sabit aralıklı (ör. her 15 dakikada bir: 08:00, 08:15, 08:30, 08:45) otobüs
kaldırmak yerine, saat içi ders/mesai zili varış yoğunluğu eğrisini modelleyerek:
1. Pik yığılma dakikalarında sefer aralıklarını otomatik sıklaştırır, sakin
   dakikalarda seyrekleştirir.
2. En yoğun tek seferdeki araç içi pik yükü düşürerek yolcu sıkışıklığını azaltır.
3. Yolcunun durakta ortalama bekleme süresini (dakika) ve seferler arası yük
   dengesizliğini (standart sapma) minimize eder.
"""
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .optimizer import BUS_SPECS, HourlyOptimizationResult


@dataclass
class TripSlot:
    trip_no: int
    departure_minute: int
    departure_time: str
    headway_from_prev_min: int
    window_end_minute: int
    expected_peak_load: float
    occupancy_pct: float
    avg_passenger_wait_min: float
    status: str


@dataclass
class DynamicScheduleResult:
    hat_id: str
    yon: str
    saat: int
    num_trips: int
    vehicle_type: str
    vehicle_capacity: int
    comfortable_limit: int
    total_corridor_demand: float
    arrival_profile: str
    # Sabit Aralıklı Mevcut Tarife Metrikleri
    fixed_departures: list[str]
    fixed_avg_wait_min: float
    fixed_max_bus_load: float
    fixed_load_std: float
    fixed_overcrowded_trips: int
    # AI Dinamik Tarife Metrikleri
    dynamic_departures: list[str]
    dynamic_avg_wait_min: float
    dynamic_max_bus_load: float
    dynamic_load_std: float
    dynamic_overcrowded_trips: int
    # İyileşme Kazanımları
    wait_time_saved_min: float
    wait_time_reduction_pct: float
    peak_load_reduction_passengers: float
    load_balance_improvement_pct: float
    decision_summary: str
    trips: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DynamicHeadwayScheduler:
    """
    Saat içi yolcu geliş eğrisi üzerinde Iso-Load başlatma ve koordinat inişi
    (Coordinate Descent) ile optimal otobüs kalkış dakikalarını hesaplar.
    """

    def __init__(
        self,
        min_headway_min: int = 4,
        wait_weight: float = 1.0,
        imbalance_weight: float = 2.0,
        overcrowd_weight: float = 30.0,
        surge_load_ratio_threshold: float = 0.65,
    ) -> None:
        if min_headway_min < 1:
            raise ValueError("min_headway_min en az 1 dakika olmalıdır.")
        self.min_headway_min = int(min_headway_min)
        self.wait_weight = float(wait_weight)
        self.imbalance_weight = float(imbalance_weight)
        self.overcrowd_weight = float(overcrowd_weight)
        self.surge_load_ratio_threshold = float(surge_load_ratio_threshold)

    @staticmethod
    def _build_arrival_grid(
        total_demand: float,
        profile: str = "surge",
        peak_minute: float = 18.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        [0, 60] dakika aralığını 0.1 dk çözünürlükle ayrıklaştırır ve yolcu
        varış yoğunluğu ile kümülatif talep eğrisini üretir.
        """
        grid_t = np.linspace(0.0, 60.0, 601)
        dt = 0.1
        mids = 0.5 * (grid_t[:-1] + grid_t[1:])

        if profile == "uniform":
            density = np.ones_like(grid_t)
        elif profile == "surge":
            # Ders/mesai zili öncesi ana dalga + saat sonuna doğru ikincil dalga
            primary_wave = 2.6 * np.exp(-0.5 * ((grid_t - peak_minute) / 7.5) ** 2)
            secondary_wave = 0.9 * np.exp(-0.5 * ((grid_t - 44.0) / 8.0) ** 2)
            base_flow = 0.45
            density = base_flow + primary_wave + secondary_wave
        else:
            raise ValueError(
                f"Geçersiz arrival_profile: {profile}. Beklenen: 'surge' veya 'uniform'"
            )

        seg_raw = 0.5 * (density[:-1] + density[1:]) * dt
        total_raw = float(np.sum(seg_raw))
        scale = (float(total_demand) / total_raw) if total_raw > 0 else 0.0

        bin_passengers = seg_raw * scale
        cum_arrivals = np.concatenate([[0.0], np.cumsum(bin_passengers)])
        return grid_t, mids, bin_passengers, cum_arrivals

    def _evaluate_departures(
        self,
        departures: list[int],
        mids: np.ndarray,
        bin_passengers: np.ndarray,
        total_demand: float,
        capacity: int,
        comfortable_limit: int,
    ) -> dict[str, Any]:
        """Verilen kalkış dakikaları için sefer yükleri, bekleme süresi ve maliyeti hesaplar."""
        n_trips = len(departures)
        boundaries = np.asarray([*departures, 60], dtype=float)

        if total_demand <= 0.0:
            loads = np.zeros(n_trips, dtype=float)
            per_trip_wait = np.zeros(n_trips, dtype=float)
            avg_wait = 0.0
        else:
            bus_idx = np.clip(
                np.searchsorted(boundaries[1:], mids, side="right"),
                0,
                n_trips - 1,
            )
            next_dep = boundaries[1:][bus_idx]
            wait_min = np.maximum(0.0, next_dep - mids)

            loads = np.bincount(bus_idx, weights=bin_passengers, minlength=n_trips)
            wait_sums = np.bincount(
                bus_idx,
                weights=bin_passengers * wait_min,
                minlength=n_trips,
            )
            per_trip_wait = np.divide(
                wait_sums,
                loads,
                out=np.zeros_like(wait_sums),
                where=loads > 1e-9,
            )
            avg_wait = float(np.sum(wait_sums)) / total_demand

        max_load = float(np.max(loads))
        min_load = float(np.min(loads))
        load_std = float(np.std(loads))
        overcrowded_trips = int(np.sum(loads > comfortable_limit))

        imbalance_ratio = (max_load - min_load) / max(1, capacity)
        overcrowd_penalty = float(
            np.sum(np.maximum(0.0, (loads - comfortable_limit) / max(1, capacity)) ** 2)
        )
        objective = (
            self.wait_weight * avg_wait
            + self.imbalance_weight * imbalance_ratio
            + self.overcrowd_weight * overcrowd_penalty
        )

        return {
            "loads": loads,
            "per_trip_wait": per_trip_wait,
            "avg_wait_min": avg_wait,
            "max_bus_load": max_load,
            "load_std": load_std,
            "overcrowded_trips": overcrowded_trips,
            "objective": objective,
        }

    def _optimize_departures(
        self,
        num_trips: int,
        grid_t: np.ndarray,
        mids: np.ndarray,
        bin_passengers: np.ndarray,
        cum_arrivals: np.ndarray,
        total_demand: float,
        capacity: int,
        comfortable_limit: int,
    ) -> list[int]:
        """Iso-Load ters kümülatif başlatma + koordinat inişi ile optimal dakikaları bulur."""
        if num_trips <= 1:
            return [0]

        eff_min_gap = min(self.min_headway_min, max(1, 60 // num_trips))

        if total_demand <= 0.0:
            deps = [int(round(60.0 * k / num_trips)) for k in range(num_trips)]
        else:
            # Newell karekök yasası + Iso-Load hibriti: hem beklemeyi hem yük dengesizliğini azaltır
            hybrid_weights = np.power(np.maximum(bin_passengers, 0.0), 0.65)
            hybrid_cum = np.concatenate([[0.0], np.cumsum(hybrid_weights)])
            hybrid_total = float(hybrid_cum[-1])
            targets = [hybrid_total * k / num_trips for k in range(1, num_trips)]
            deps = [0] + [
                int(round(float(np.interp(tgt, hybrid_cum, grid_t))))
                for tgt in targets
            ]

        # İleri ve geri geçişle minimum güvenlik aralığını garanti altına al
        deps[0] = 0
        for k in range(1, num_trips):
            deps[k] = max(deps[k], deps[k - 1] + eff_min_gap)
        for k in range(num_trips - 1, 0, -1):
            upper_bound = 60 - (num_trips - k) * eff_min_gap
            deps[k] = min(deps[k], max(k * eff_min_gap, upper_bound))

        best_eval = self._evaluate_departures(
            deps, mids, bin_passengers, total_demand, capacity, comfortable_limit
        )

        # Koordinat inişi (Coordinate Descent) ile ince ayar
        for _ in range(15):
            improved = False
            for k in range(1, num_trips):
                low = deps[k - 1] + eff_min_gap
                high = (deps[k + 1] if k + 1 < num_trips else 60) - eff_min_gap
                if low > high:
                    continue

                best_c = deps[k]
                for candidate in range(low, high + 1):
                    if candidate == deps[k]:
                        continue
                    trial = deps.copy()
                    trial[k] = candidate
                    trial_eval = self._evaluate_departures(
                        trial, mids, bin_passengers, total_demand, capacity, comfortable_limit
                    )
                    if trial_eval["objective"] + 1e-9 < best_eval["objective"]:
                        best_eval = trial_eval
                        best_c = candidate
                        improved = True

                deps[k] = best_c

            if not improved:
                break

        return deps

    def optimize_hour_schedule(
        self,
        hat_id: str,
        yon: str,
        saat: int,
        num_trips: int,
        corridor_peak_demand: float,
        vehicle_type: str = "standard",
        arrival_profile: str | None = None,
        peak_minute: float = 18.0,
    ) -> DynamicScheduleResult:
        """
        Tek bir saat dilimi için sabit aralıklı kalkış tarifesi ile AI dinamik
        kalkış dakikalarını kıyaslar ve sefer bazlı ayrıntılı çizelge üretir.
        """
        if num_trips < 1 or num_trips > 60:
            raise ValueError("num_trips 1 ile 60 arasında olmalıdır.")
        if vehicle_type not in BUS_SPECS:
            raise ValueError(f"Geçersiz vehicle_type: {vehicle_type}")

        spec = BUS_SPECS[vehicle_type]
        capacity = int(spec["capacity"])
        comfortable_limit = int(spec["comfortable_limit"])

        # Statik saat listesi yerine tahmin edilen talep/kapasite oranına göre dinamik profil seçimi
        load_ratio = float(corridor_peak_demand) / max(1, num_trips * comfortable_limit)
        profile = arrival_profile or (
            "surge" if load_ratio >= self.surge_load_ratio_threshold else "uniform"
        )

        grid_t, mids, bin_passengers, cum_arrivals = self._build_arrival_grid(
            total_demand=corridor_peak_demand,
            profile=profile,
            peak_minute=peak_minute,
        )

        # 1. Sabit Aralıklı Mevcut Tarife (Baseline)
        fixed_mins = [int(round(60.0 * k / num_trips)) for k in range(num_trips)]
        fixed_eval = self._evaluate_departures(
            fixed_mins, mids, bin_passengers, corridor_peak_demand, capacity, comfortable_limit
        )

        # 2. Dinamik AI Kalkış Dakikaları
        dyn_mins = self._optimize_departures(
            num_trips=num_trips,
            grid_t=grid_t,
            mids=mids,
            bin_passengers=bin_passengers,
            cum_arrivals=cum_arrivals,
            total_demand=corridor_peak_demand,
            capacity=capacity,
            comfortable_limit=comfortable_limit,
        )
        dyn_eval = self._evaluate_departures(
            dyn_mins, mids, bin_passengers, corridor_peak_demand, capacity, comfortable_limit
        )

        # Sefer bazlı çizelge oluştur
        trip_slots: list[TripSlot] = []
        for idx, dep_min in enumerate(dyn_mins):
            prev_min = dyn_mins[idx - 1] if idx > 0 else 0
            next_min = dyn_mins[idx + 1] if idx + 1 < num_trips else 60
            load_val = float(dyn_eval["loads"][idx])
            occ_pct = round((load_val / capacity) * 100, 1)

            if load_val > capacity:
                status = "KAPASİTE AŞIMI"
            elif load_val > comfortable_limit:
                status = "YOĞUN SEFER"
            elif load_val <= BUS_SPECS["midibus"]["comfortable_limit"]:
                status = "RAHAT / MİDİBÜS UYGUN"
            else:
                status = "DENGELİ"

            trip_slots.append(
                TripSlot(
                    trip_no=idx + 1,
                    departure_minute=dep_min,
                    departure_time=f"{saat:02d}:{dep_min:02d}",
                    headway_from_prev_min=0 if idx == 0 else (dep_min - prev_min),
                    window_end_minute=next_min,
                    expected_peak_load=round(load_val, 1),
                    occupancy_pct=occ_pct,
                    avg_passenger_wait_min=round(float(dyn_eval["per_trip_wait"][idx]), 2),
                    status=status,
                )
            )

        wait_saved = round(fixed_eval["avg_wait_min"] - dyn_eval["avg_wait_min"], 2)
        wait_red_pct = round(
            (wait_saved / fixed_eval["avg_wait_min"] * 100)
            if fixed_eval["avg_wait_min"] > 0
            else 0.0,
            1,
        )
        peak_load_red = round(fixed_eval["max_bus_load"] - dyn_eval["max_bus_load"], 1)
        std_imp_pct = round(
            ((fixed_eval["load_std"] - dyn_eval["load_std"]) / fixed_eval["load_std"] * 100)
            if fixed_eval["load_std"] > 1e-6
            else 0.0,
            1,
        )

        fixed_labels = [f"{saat:02d}:{m:02d}" for m in fixed_mins]
        dyn_labels = [f"{saat:02d}:{m:02d}" for m in dyn_mins]

        if profile == "uniform":
            summary = (
                f"TEKDÜZE TALEP: {num_trips} sefer için sabit {round(60 / num_trips)} dk aralık "
                f"({', '.join(dyn_labels)}) zaten optimum."
            )
        else:
            load_clause = (
                f"en yoğun araç doluluğu {fixed_eval['max_bus_load']:.1f} -> "
                f"{dyn_eval['max_bus_load']:.1f} yolcuya düşürüldü"
                if peak_load_red > 0
                else f"en yoğun araç doluluğu ({dyn_eval['max_bus_load']:.1f} yolcu) korundu"
            )
            wait_clause = (
                f"ortalama bekleme süresi %{wait_red_pct} ({wait_saved:.2f} dk) azaltıldı."
                if wait_saved > 0
                else "ortalama bekleme süresi korundu."
            )
            summary = (
                f"DİNAMİK ÇİZELGELEME: Kalkış dakikaları pik dalgaya kaydırılarak "
                f"{load_clause}, {wait_clause}"
            )

        return DynamicScheduleResult(
            hat_id=hat_id,
            yon=yon,
            saat=saat,
            num_trips=num_trips,
            vehicle_type=vehicle_type,
            vehicle_capacity=capacity,
            comfortable_limit=comfortable_limit,
            total_corridor_demand=round(float(corridor_peak_demand), 1),
            arrival_profile=profile,
            fixed_departures=fixed_labels,
            fixed_avg_wait_min=round(fixed_eval["avg_wait_min"], 2),
            fixed_max_bus_load=round(fixed_eval["max_bus_load"], 1),
            fixed_load_std=round(fixed_eval["load_std"], 2),
            fixed_overcrowded_trips=fixed_eval["overcrowded_trips"],
            dynamic_departures=dyn_labels,
            dynamic_avg_wait_min=round(dyn_eval["avg_wait_min"], 2),
            dynamic_max_bus_load=round(dyn_eval["max_bus_load"], 1),
            dynamic_load_std=round(dyn_eval["load_std"], 2),
            dynamic_overcrowded_trips=dyn_eval["overcrowded_trips"],
            wait_time_saved_min=wait_saved,
            wait_time_reduction_pct=wait_red_pct,
            peak_load_reduction_passengers=peak_load_red,
            load_balance_improvement_pct=std_imp_pct,
            decision_summary=summary,
            trips=[asdict(t) for t in trip_slots],
        )

    def trip_load_shares(
        self,
        departures: list[int],
        profile: str = "surge",
        peak_minute: float = 18.0,
    ) -> list[float]:
        """
        Verilen kalkış dakikaları için saatlik talebin her sefere düşen payını
        (toplamı 1.0) döndürür. Pik dalga profiliyle en yoğun seferin payı
        ortalamanın belirgin üzerine çıkar.
        """
        return self.plan_metrics(departures, profile, peak_minute)["shares"]

    def plan_metrics(
        self,
        departures: list[int],
        profile: str = "surge",
        peak_minute: float = 18.0,
    ) -> dict[str, Any]:
        """Sefer talep payları ile ortalama ve sefer bazlı yolcu bekleme süresi (dk)."""
        _, mids, bins, _ = self._build_arrival_grid(1.0, profile, peak_minute)
        ev = self._evaluate_departures(departures, mids, bins, 1.0, 1, 1)
        return {
            "shares": [float(x) for x in ev["loads"]],
            "avg_wait_min": float(ev["avg_wait_min"]),
            "per_trip_wait_min": [float(x) for x in ev["per_trip_wait"]],
        }

    def schedule_from_optimization_result(
        self,
        opt_result: HourlyOptimizationResult,
        arrival_profile: str | None = None,
        peak_minute: float = 18.0,
    ) -> DynamicScheduleResult:
        """`FleetOptimizer.optimize_route_hour` çıktısını doğrudan dakika çizelgesine dönüştürür."""
        resolved_profile = arrival_profile or (
            "surge" if opt_result.extra_trips > 0 else None
        )
        return self.optimize_hour_schedule(
            hat_id=opt_result.hat_id,
            yon=opt_result.yon,
            saat=opt_result.saat,
            num_trips=opt_result.ai_trips,
            corridor_peak_demand=float(opt_result.peak_onboard_load),
            vehicle_type=opt_result.ai_vehicle_type,
            arrival_profile=resolved_profile,
            peak_minute=peak_minute,
        )
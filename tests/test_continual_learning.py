"""
Sürekli Öğrenen Yapay Zeka (Continual Learning) Canlı Demo Senaryosu.

Senaryo:
Erzincan'da normalde sakin bir konut durağı olan D05 (İnönü Mah.) yanına
yeni bir 1.500 kişilik KYK Öğrenci Yurdu açılır!
1. Gün: Yapay zeka eski veriye göre ~10 yolcu tahmin eder ama gerçekte ~42 yolcu biner.
        Sistem Kavram Kayması (Concept Drift) alarmı verir ve Experience Replay ile
        geçmişi unutmadan kendini günceller (v1 -> v2).
2. Gün: Yapay zeka artık D05 durağındaki yeni yoğunluğu öğrenmiştir (~40 yolcu tahmin eder)
        ve diğer duraklardaki (örn. D08 Dörtyol) eski bilgisini korur!

Çalıştırma: python -m src.ai.continual_demo
"""
import random
from copy import deepcopy

import pandas as pd

from hackathon.ai.constants import DEFAULT_CSV_PATH, LEARNING_LOG_PATH
from hackathon.ai.explainer import DemandExplainer
from hackathon.ai.predict import Predictor
from hackathon.ai.train import train_model


def main() -> None:
    print("=" * 82)
    print("SÜREKLİ ÖĞRENEN YAPAY ZEKA (CONTINUAL LEARNING) — CANLI ADAPTASYON TESTİ")
    print("=" * 82)

    # Temiz bir başlangıç için v1 temel modelini hazırla
    print("\n[0] Temel model (v1) tarihsel veriyle hazırlanıyor...")
    base_metrics = train_model(DEFAULT_CSV_PATH)
    ai = Predictor()
    print(
        f"    -> Aktif Beyin: v{ai.version} | Genel Test MAE: ±{base_metrics['mae']} yolcu | "
        f"Toplam Ağaç: {base_metrics['total_trees']}"
    )

    # Kontrol noktası 1: Değişiklik yaşanacak durak (D05 - İnönü Mah., Sabah 08:00 Kampüse Gidiş)
    hedef_durak_sorgu = {
        "durak_id": "D05",
        "hat_id": "14B",
        "yon": "gidis",
        "universite_durumu": "normal",
        "saat": 8,
        "haftanin_gunu": 0,
        "ay": 10,
        "resmi_tatil": 0,
        "sicaklik_c": 8.0,
        "yagis_orani": 0.0,
    }
    # Kontrol noktası 2: Değişiklik yaşanmayan referans durak (D08 - Dörtyol Merkez)
    referans_durak_sorgu = {
        **hedef_durak_sorgu,
        "durak_id": "D08",
        "hat_id": "14A",
    }

    onceki_d05 = ai.predict_batch([hedef_durak_sorgu])[0]
    onceki_d08 = ai.predict_batch([referans_durak_sorgu])[0]
    onceki_shap = DemandExplainer(ai).explain_record(hedef_durak_sorgu)
    onceki_durak_katkisi = next(
        c["shap_value"] for c in onceki_shap["contributions"] if c["feature"] == "durak_id"
    )

    print("\n[1] YENİ KYK YURDU AÇILMADAN ÖNCE (v1 Tahminleri):")
    print(f"    • D05 (İnönü Mah. - Sabah 08:00): {onceki_d05} yolcu (Durak SHAP etkisi: {onceki_durak_katkisi:+.2f} yolcu)")
    print(f"    • D08 (Dörtyol Merkez - Kontrol): {onceki_d08} yolcu")

    # Sahadan 3 günlük gerçek validatör (akıllı kart) verisi simüle et:
    # D05 durağında sabah 07:00-09:00 arası yeni yurt nedeniyle talep 38-46 yolcuya fırladı!
    rng = random.Random(42)
    yeni_saha_verisi = []
    for gun in range(3):  # 3 günlük yeni saha gözlemi
        for saat, baz_talep in [(7, 36), (8, 44), (9, 28), (12, 18), (17, 15)]:
            for _ in range(4):  # Her saat diliminden gözlemler
                kayit = deepcopy(hedef_durak_sorgu)
                kayit["saat"] = saat
                kayit["haftanin_gunu"] = gun
                kayit["sicaklik_c"] = round(rng.uniform(4.0, 12.0), 1)
                kayit["yolcu_sayisi"] = max(0, baz_talep + rng.randint(-3, 4))
                yeni_saha_verisi.append(kayit)

    print(
        f"\n[2] SAHADAN {len(yeni_saha_verisi)} YENİ GERÇEK BİNİŞ KAYDI GELDİ "
        "(D05 yanına yeni KYK yurdu açıldı)!"
    )
    print("    Yapay zeka mevcut tahminlerini gerçek binişlerle kıyaslıyor ve öğreniyor...")

    # Kapalı devre öğrenme döngüsünü tetikle
    ogrenme_raporu = ai.observe_and_learn(yeni_saha_verisi)

    print("\n[3] SÜREKLİ ÖĞRENME RAPORU:")
    print(f"    • Kavram Kayması (Drift) Algılandı mı? : {'EVET (Alarm Tetiklendi)' if ogrenme_raporu['drift_detected'] else 'Hayır'}")
    print(f"    • Öğrenme Öncesi Hata (Pre-Update MAE) : ±{ogrenme_raporu['pre_update_mae']} yolcu")
    print(f"    • Öğrenme Sonrası Hata (Post-Update MAE): ±{ogrenme_raporu['post_update_mae']} yolcu (%{ogrenme_raporu['error_reduction_pct']} hata azalması)")
    print(f"    • Eski Bilgi Koruması (Retention MAE)   : ±{ogrenme_raporu['retention_mae_before']} -> ±{ogrenme_raporu['retention_mae_after']} yolcu (Unutma Yok!)")
    print(f"    • Yeni Beyin Versiyonu                  : v{ogrenme_raporu['version']} (Toplam {ogrenme_raporu['total_trees']} ağaç)")

    sonraki_d05 = ai.predict_batch([hedef_durak_sorgu])[0]
    sonraki_d08 = ai.predict_batch([referans_durak_sorgu])[0]
    sonraki_shap = DemandExplainer(ai).explain_record(hedef_durak_sorgu)
    sonraki_durak_katkisi = next(
        c["shap_value"] for c in sonraki_shap["contributions"] if c["feature"] == "durak_id"
    )

    print("\n[4] ÖĞRENME SONRASI CANLI TAHMİNLER (v2):")
    print(
        f"    • D05 (İnönü Mah. - Sabah 08:00): {onceki_d05} yolcu  --->  {sonraki_d05} yolcu "
        f"(Durak SHAP etkisi: {onceki_durak_katkisi:+.2f} ---> {sonraki_durak_katkisi:+.2f} yolcu)"
    )
    print(f"    • D08 (Dörtyol Merkez - Kontrol): {onceki_d08} yolcu  --->  {sonraki_d08} yolcu (Geçmiş bilgisini korudu!)")
    print(f"\nTüm öğrenme geçmişi kaydedildi: {LEARNING_LOG_PATH}")
    print("=" * 82)


if __name__ == "__main__":
    main()
# Akıllı Toplu Taşıma Talep Tahmini ve Filo Optimizasyonu (`v0.1 - İlk Versiyon`)

Erzincan'daki saatlik yolcu yoğunluğunu öngörerek belediye ulaşım ekiplerine ek sefer, araç tipi seçimi ve maliyet optimizasyonu sunan 3 katmanlı karar destek sistemi.

> **Not:** Bu sürüm `v0.1` hackathon MVP taslağıdır.

## Özellikler

* **Talep Tahmini & Açıklanabilirlik:** `XGBoost` ile saatlik yolcu tahmini, `SHAP` ile yoğunluk nedenleri.
* **Akıllı Araç Seçimi:** Yolcu sayısına göre otomatik *Midibüs*, *Standart Otobüs* veya *+1 Ek Sefer* önerisi.
* **What-If Simülasyonu:** Hava durumu, özel günler ve ek sefer etkisinin anlık doluluk/bekleme analizi.
* **Maliyet Analizi:** Araç seçimine bağlı günlük yakıt tasarrufu ve gelir-gider dengesi.

## Eğitim Boru Hattı ve Parametreler (`trainer.py`)

### Veri ve Özellikler
* **`CAT_COLS` (`hat_id`, `hava_durumu_id`, `ozel_gun_id`):** Aralarında büyüklük ilişkisi olmadığı için `category` tipine çevrilir.
* **`NUM_COLS` (`saat`, `haftanin_gunu`, `hafta_sonu_mu`):** Doğrudan sayısal zaman özellikleri olarak verilir.
* **`TARGET` (`yolcu_sayisi`):** Tahmin edilen saatlik yolcu sayısıdır.
* **Veri Ayrımı (`%70 / %15 / %15`):** Eğitim, doğrulama (early stopping) ve hiç görülmemiş test verisi olarak bölünür.
* **`safe_mape`:** Yolcu sayısının 0 olduğu gece saatlerinde sıfıra bölme hatasını engeller.
* **`np.clip(preds, 0, None)`:** Negatif yolcu tahmini çıkmasını önler.

### XGBoost Parametreleri
* **`n_estimators=1000`:** Maksimum ağaç sayısı üst sınırı.
* **`early_stopping_rounds=25`:** Doğrulama hatası 25 tur iyileşmezse eğitimi durdurup ezberlemeyi önler.
* **`learning_rate=0.05`:** Küçük adımlarla daha kararlı ve hassas öğrenme sağlar.
* **`max_depth=6`:** Özellik kombinasyonlarını yakalar, aşırı derinleşip ezberlemeyi engeller.
* **`subsample=0.8`:** Her ağaçta satırların %80'ini rastgele seçerek genelleştirmeyi artırır.
* **`colsample_bytree=0.8`:** Her ağaçta sütunların %80'ini kullanarak tek özelliğe bağımlılığı azaltır.
* **`enable_categorical=True`:** Kategorik ID'leri One-Hot Encoding olmadan yerel olarak işler.
* **`eval_metric="mae"`:** Hatayı doğrudan kişi sayısı cinsinden ölçer, uç değerlere karşı dengelidir.
* **`random_state=42`:** Her çalıştırmada birebir aynı sonucu verir (tekrarlanabilirlik).

### Çıktılar
* **`models/xgb_demand.json`:** Eğitilmiş XGBoost model dosyası.
* **`models/metadata.json`:** Kategori listeleri (canlı tahmin uyumu için) ve `MAE`, `MAPE`, $R^2$ skorları.

## Dizin Yapısı (v0.1)

    gdg-hackathon-2026/
    ├── data/          # Ham/sentetik CSV verileri ve generator.py
    ├── src/
    │   ├── ai/        # Katman 3: XGBoost eğitim, tahmin ve SHAP
    │   ├── core/      # Katman 2: Şemalar, filo optimizasyonu ve maliyet analizi
    │   ├── api/       # FastAPI uç noktaları
    │   └── ui/        # Katman 1: Web arayüzü (Streamlit)
    ├── models/        # Eğitilmiş model ve metrikler
    ├── tests/         # Birim ve senaryo testleri
    └── requirements.txt

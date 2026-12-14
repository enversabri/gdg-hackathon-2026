# Akıllı Toplu Taşıma Talep Tahmini ve Filo Optimizasyonu (`v0.1 - İlk Versiyon`)

Erzincan'daki saatlik yolcu yoğunluğunu öngörerek belediye ulaşım ekiplerine ek sefer, araç tipi seçimi ve maliyet optimizasyonu sunan 3 katmanlı karar destek sistemi.

> **Not:** Bu sürüm `v0.1` hackathon MVP taslağıdır.

## Özellikler
- **Talep Tahmini & Açıklanabilirlik:** `XGBoost` ile saatlik yolcu tahmini, `SHAP` ile yoğunluk nedenleri.
- **Akıllı Araç Seçimi:** Yolcu sayısına göre otomatik *Midibüs*, *Standart Otobüs* veya *+1 Ek Sefer* önerisi.
- **What-If Simülasyonu:** Hava durumu, özel günler ve ek sefer etkisinin anlık doluluk/bekleme analizi.
- **Maliyet Analizi:** Araç seçimine bağlı günlük yakıt tasarrufu ve gelir-gider dengesi.

## Dizin Yapısı (v0.1)
```text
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
```

## Veri Notu
Gerçek biniş verileri kısıtlı olduğundan ilk eğitim Erzincan hat kurallarına dayalı sentetik veri (`data/generator.py`) ile yapılmıştır. Sistem dışarıdan CSV yüklenerek yeniden eğitilebilir.

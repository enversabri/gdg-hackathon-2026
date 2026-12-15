# ANTİ-MÜHENDİSLER

**Hackathon'26 · Takım 14**
GDG on Campus Erzincan Binali Yıldırım Üniversitesi · 14 Aralık 2026

<p align="center">
  <img src="presentation/1.png" alt="Sunum Slayt 1" width="820">
</p>

<details>
<summary>Tüm sunum slaytlarını göster (1–14)</summary>
<br>

| Slayt 1 | Slayt 2 |
| :---: | :---: |
| ![Slayt 1](presentation/1.png) | ![Slayt 2](presentation/2.png) |
| **Slayt 3** | **Slayt 4** |
| ![Slayt 3](presentation/3.png) | ![Slayt 4](presentation/4.png) |
| **Slayt 5** | **Slayt 6** |
| ![Slayt 5](presentation/5.png) | ![Slayt 6](presentation/6.png) |
| **Slayt 7** | **Slayt 8** |
| ![Slayt 7](presentation/7.png) | ![Slayt 8](presentation/8.png) |
| **Slayt 9** | **Slayt 10** |
| ![Slayt 9](presentation/9.png) | ![Slayt 10](presentation/10.png) |
| **Slayt 11** | **Slayt 12** |
| ![Slayt 11](presentation/11.png) | ![Slayt 12](presentation/12.png) |
| **Slayt 13** | **Slayt 14** |
| ![Slayt 13](presentation/13.png) | ![Slayt 14](presentation/14.png) |

</details>

---

## Proje

### Erzincan Akıllı Ulaşım

Erzincan'ın üniversite–merkez hatları **14-A** ve **14-B** için yolcu yoğunluğu tahmini ve sefer planlama sistemi.

- **Yolcu için:** Bindiği durakta, seçtiği saatte otobüsün ne kadar dolu geleceğini binmeden önce gösterir. Soğuk havada evden ne zaman çıkması gerektiğini hesaplar.
- **Belediye için:** Günün hangi saatlerinde ek sefer gerektiğini, hangi saatlerde midibüsün yettiğini ve kalkış dakikalarının nasıl kaydırılabileceğini öneri listesi olarak sunar; yakıt etkisini hesaplar.

Tahminler, saat, gün, akademik dönem, resmi tatil ve hava durumunu birlikte değerlendiren bir XGBoost modelinden gelir. Her tahminin gerekçesi SHAP ile açıklanır. Sahadan gerçek yolcu sayıları geldikçe model kendini günceller.

> **Not:** Bu sürüm **sentetik veri** ile çalışır. Veri; belediyenin 14-B hat bilgileri, MGM iklim istatistikleri ve resmi tatil takvimi esas alınarak `data/generator.py` ile üretilmiştir. Tahminler ve tasarruf rakamları gerçek bilet verisiyle henüz doğrulanmamıştır.

### Öne çıkan özellikler

**Yolcu sayfası** (`/`)
- **Otomatik doldurma:** Saat, gün, takvim ve seçilen saatin hava tahmini (Open-Meteo) otomatik gelir.
- **Sefer doluluğu:** Her seferin seçilen duraktaki tahmini doluluğu: *oturacak yer var*, *ayakta*, *çok kalabalık*, *araç dolu*. Kalabalık seferde daha rahat bir sefer önerilir.
- **Soğuk hava önerisi:** Hava 5°C'nin altındaysa bir pencere açılır. Evden en geç ne zaman çıkılacağını canlı geri sayımla gösterir. Kapalı durakta beklemenin, açık durakta uzun bekleme varsa yakındaki kapalı durağa geçmenin önerisini yapar.
- **Görsel özet:** Güzergâh boyunca doluluk şeridi, renkli harita, durağın gün boyu yoğunluğu ve tahmini etkileyen faktörler.
- **Mobil uyum:** Telefonda tam kullanılabilir.

**Yönetim paneli** (`/ui/admin.html`)
- **Günün önerileri:** Önce karar gelir: *"07:00–09:00 · 1 ek sefer ekleyin"*, *"19:00–23:00 · Midibüse geçin"*, *"Yedek araç gerekiyor"*. Her önerinin gerekçesi ve etkisi (yolcu, yakıt) yanında yazar.
- **Seçili saat ayrıntısı:** Harita, kalkış çizelgesi (mevcut tarife ve önerilen plan), durak bazında yük ve faktörler.
- **Otobüsler:** Araç kayıtları ve bakım takibi. Kayıtlı araç sayısı, önerilen planın filo sınırını belirler.
- **Geçmiş:** Yüklenen gerçek sayımlar ile tahminlerin günlük karşılaştırması.
- **Model:** Model başarısı, faktör önemleri, talep değişimi takibi; CSV ile gerçek veri yükleyip modeli güncelleme.

### Kullanılan teknolojiler

| Katman | Teknoloji |
|---|---|
| Tahmin modeli | XGBoost, scikit-learn, pandas, NumPy |
| Açıklanabilirlik | TreeSHAP (XGBoost yerleşik) |
| API | FastAPI, Uvicorn, Pydantic |
| Veritabanı | SQLite |
| Arayüz | HTML, Tailwind CSS, Leaflet + OpenStreetMap |
| Dış servisler | Open-Meteo (hava), Nager.Date (resmi tatil) |
## Çalıştırma

**Gereksinimler:** Python 3.10 veya üzeri (3.12 ile test edildi). İnternet bağlantısı önerilir; hava durumu, harita ve sayfa stilleri internetten yüklenir.

Proje kök dizininde:

```bash
# 1. Sanal ortam
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Bağımlılıklar
pip install -r requirements.txt
pip install -e .                     # pyproject.toml yoksa: export PYTHONPATH=src

# 3. Sentetik veriyi üret ve modeli eğit
python data/generator.py
python -m hackathon.ai.train

# 4. Sunucuyu başlat
uvicorn hackathon.api.app:app --reload

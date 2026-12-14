<<<<<<< HEAD
# Erzincan Akıllı Ulaşım

Erzincan'ın üniversite–merkez hatları **14-A** ve **14-B** için yolcu yoğunluğu tahmini ve sefer planlama sistemi.

- **Yolculara:** Bindikleri durakta, seçtikleri saatte otobüsün ne kadar dolu geleceğini gösterir.
- **Belediyeye:** Hangi saatte ek sefer gerektiğini, hangi saatlerde midibüsün yettiğini ve kalkış dakikalarının nasıl kaydırılabileceğini önerir.

> **Önemli:** Bu sürüm **sentetik (üretilmiş) veri** ile çalışır. Veri; belediyenin 14-B hat bilgileri, MGM iklim istatistikleri ve resmi tatil takvimi esas alınarak `data/generator.py` ile üretilir. Tahminler ve tasarruf rakamları gerçek bilet verisiyle henüz doğrulanmamıştır.

---

## İçindekiler

1. [Özellikler](#özellikler)
2. [Proje yapısı](#proje-yapısı)
3. [Gereksinimler](#gereksinimler)
4. [Kurulum](#kurulum)
5. [Çalıştırma](#çalıştırma)
6. [Sayfalar ve giriş bilgileri](#sayfalar-ve-giriş-bilgileri)
7. [API uç noktaları](#api-uç-noktaları)
8. [Veri dosyaları](#veri-dosyaları)
9. [Yapılandırma](#yapılandırma)
10. [Nasıl çalışıyor?](#nasıl-çalışıyor)
11. [Varsayımlar ve sınırlamalar](#varsayımlar-ve-sınırlamalar)
12. [Testler](#testler)
13. [Sorun giderme](#sorun-giderme)

---

## Özellikler

### Yolcu sayfası (`/`)
- **Otomatik doldurma:** Saat, gün, ay, resmi tatil ve akademik dönem otomatik gelir. Sıcaklık ve yağış, seçilen gün ve saatin hava tahmininden (Open-Meteo) alınır.
- **Sefer doluluğu:** Seçilen duraktan geçen her seferin tahmini doluluğu: *oturacak yer var*, *ayakta yolculuk*, *çok kalabalık* veya *araç dolu*. Kalabalık bir sefer varsa daha rahat bir sefer önerilir.
- **Soğuk hava kartı:** Hava 5°C'nin altındayken seçilen sefer için evden en geç ne zaman çıkılması gerektiğini hesaplar; sefer şu anki saate denk geliyorsa canlı geri sayım gösterir. Kapalı durakta erken gelip beklenebileceğini söyler. Açık durakta uzun bekleme olacaksa, aynı otobüsün geçtiği ve zamanında ulaşılabilen bir kapalı durağı önerir. Yürüme süresini kullanıcı girer.
- **Güzergâh şeridi ve harita:** En kalabalık seferin sonraki duraklardaki doluluğu, renkli bir şerit ve harita üzerinde gösterilir.
- **Gün boyu yoğunluk:** Seçilen durakta saat saat tahmini biniş; en yoğun ve en sakin saat.
- **Tahmini etkileyen faktörler:** Saat, durak, hava gibi her etkenin tahmine katkısı (SHAP).
- **Hat yoğunluğu:** Hattın gün boyunca her saatteki en kalabalık seferi.

### Yönetim paneli (`/ui/admin.html`)
- **Panel:**
  - Mevcut tarife ile önerilen planın karşılaştırması: durakta kalan yolcu, en kalabalık sefer, ek sefer ya da midibüs önerisi, yakıt farkı.
  - Durak bazında araç yükü ve hat haritası.
  - Kalkış çizelgesi: mevcut tarife ve yoğunluğa göre kaydırılmış dakikalar.
  - 07:00–22:00 günlük plan ve aylık yakıt projeksiyonu.
- **Duraklar:** Her durakta saatlik biniş, iniş ve araçtaki yolcu sayısı.
- **Otobüsler:** Araç kayıtları (SQLite): ekleme, düzenleme, durum değiştirme, silme ve bakım takibi. Kayıtlı araç sayısı, önerilen planın filo sınırını belirler.
- **Geçmiş:** Yüklenen gerçek biniş sayılarının model tahminiyle günlük karşılaştırması.
- **Model:**
  - Model başarısı ve faktör önem düzeyleri.
  - Talep değişimi takibi.
  - CSV ile gerçekleşen yolcu verisi yükleyip modeli güncelleme.
  - Sürümler, öğrenme geçmişi, yeniden yükleme ve sıfırdan eğitim.

### Tahmin ve planlama çekirdeği
- **Talep tahmini:** XGBoost ile durak ve saat bazında biniş tahmini.
- **Açıklanabilirlik:** TreeSHAP ile her tahminin gerekçesi.
- **Sürekli öğrenme:** Yeni veri geldiğinde model sıfırdan eğitilmez, üzerine yeni ağaçlar eklenir. Eski verinin unutulmaması için deneyim havuzu (replay buffer) kullanılır.
- **Talep değişimi koruması:** Tek günlük sıçramalar (maç, konser) yok sayılır; model yalnızca birden fazla günde tutarlı değişim görülürse güncellenir.
- **Filo optimizasyonu:** Filo büyüklüğü ve tur süresi sınırları içinde ek sefer önerir; sakin saatlerde midibüs önerir.
- **Dinamik kalkış çizelgesi:** Ders ve mesai zili yığılmasına göre kalkış dakikalarını kaydırır.

---

## Proje yapısı

```
Hackathon/
├── data/
│   ├── generator.py             # Sentetik veri üretici
│   ├── erzincan_14ab_veri.csv   # Eğitim verisi (generator üretir)
│   ├── duraklar_14ab.csv        # Durak listesi (generator üretir)
│   ├── akademik_takvim.csv      # (İsteğe bağlı) akademik takvim
│   └── rota.db                  # SQLite: araçlar ve yüklenen gözlemler (otomatik oluşur)
├── models/                      # Eğitilen model, sürümler, deneyim havuzu, öğrenme günlüğü
├── src/hackathon/
│   ├── ai/                      # Tahmin modeli
│   │   ├── constants.py         #   Özellikler, dosya yolları, öğrenme parametreleri
│   │   ├── train.py             #   Temel eğitim + artımlı öğrenme
│   │   ├── predict.py           #   Tahmin motoru (Predictor)
│   │   ├── explainer.py         #   TreeSHAP açıklamaları
│   │   └── drift.py             #   Talep değişimi koruması (DriftGuard)
│   ├── core/                    # Planlama
│   │   ├── constants.py         #   Hatlar, araç tipleri, filo, yakıt, temsili durak konumları
│   │   ├── optimizer.py         #   Filo ve sefer optimizasyonu
│   │   ├── scheduler.py         #   Dinamik kalkış dakikaları
│   │   └── occupancy.py         #   Sefer × durak doluluk matrisi
│   ├── api/                     # FastAPI
│   │   ├── app.py               #   Uç noktalar
│   │   ├── config.py            #   Ayarlar
│   │   ├── schemas.py           #   İstek/yanıt şemaları
│   │   ├── db.py                #   SQLite katmanı
│   │   └── context.py           #   Saat, takvim, tatil ve hava durumu
│   └── ui/
│       ├── index.html           #   Yolcu sayfası
│       ├── login.html           #   Yönetici girişi
│       └── admin.html           #   Yönetim paneli
├── tests/
│   └── test_api.py              # Uçtan uca API testleri
├── requirements.txt
└── README.md
```

---

## Gereksinimler

- **Python 3.10 veya üzeri** (3.12 ve 3.13 ile test edildi)
- Python paketleri (`requirements.txt`):

| Paket | En düşük sürüm | Kullanım |
|---|---|---|
| xgboost | 2.0 | Tahmin modeli |
| scikit-learn | 1.3 | Veri bölme ve metrikler |
| pandas | 2.0 | Veri işleme |
| numpy | 1.24 | Sayısal hesaplama |
| fastapi | 0.110 | API |
| uvicorn | 0.27 | Sunucu |
| pydantic | 2.5 | Veri doğrulama |
| pytest | 8.0 | Testler |
| httpx | 0.27 | Test istemcisi |

- **İnternet bağlantısı** (isteğe bağlı ama önerilir):

| Servis | Kullanım | Bağlantı yoksa |
|---|---|---|
| Open-Meteo | Hava tahmini | Sıcaklık ve yağış elle girilir |
| Nager.Date | Resmi tatiller | Yalnızca sabit tarihli tatiller bilinir |
| Tailwind CDN | Sayfa stilleri | Sayfalar stilsiz görünür |
| Leaflet CDN ve OpenStreetMap | Harita | "Harita yüklenemedi" yazar |

Sayfanın geri kalanı internet olmadan da çalışır.

---

## Kurulum

Proje kök dizininde (`Hackathon/`):

```bash
# 1. Sanal ortam (önerilir)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Bağımlılıklar
pip install -r requirements.txt

# 3. Paketi geliştirme modunda kur (pyproject.toml varsa)
pip install -e .
#    pyproject.toml yoksa her komutta PYTHONPATH=src kullanın:
#    export PYTHONPATH=src           # Windows: set PYTHONPATH=src

# 4. Sentetik veriyi üret
python data/generator.py
#    -> data/erzincan_14ab_veri.csv (100.000 satır) ve data/duraklar_14ab.csv

# 5. Temel modeli eğit
python -m hackathon.ai.train
#    -> models/xgb_demand.json, models/metadata.json, models/replay_buffer.csv ...
```

Generator seçenekleri:

```bash
python data/generator.py --satir 200000 --tohum 7
```

---

## Çalıştırma

```bash
uvicorn hackathon.api.app:app --reload
```

> Sunucuyu mutlaka **proje kök dizininden** başlatın. Model ve veri yolları (`models/`, `data/`) bu dizine göre çözümlenir.

| Adres | İçerik |
|---|---|
| http://127.0.0.1:8000/ | Yolcu sayfası |
| http://127.0.0.1:8000/ui/login.html | Yönetici girişi |
| http://127.0.0.1:8000/docs | API belgeleri (Swagger) |

Model henüz eğitilmemişse sunucu yine açılır; `/api/health` uç noktası `model_missing` döner. Model, yönetim panelindeki **Model → Sıfırdan eğit** düğmesiyle eğitilebilir.

---

## Sayfalar ve giriş bilgileri

**Yönetici girişi:**

| Kullanıcı adı | Şifre |
|---|---|
| `admin` | `admin123` |

Giriş bilgileri `src/hackathon/api/config.py` dosyasında sabittir. Demo amaçlıdır; gerçek kullanımda değiştirilmelidir.

- Oturum 8 saat geçerlidir.
- Oturum jetonu imzalıdır, sunucu yeniden başlasa da geçerli kalır.
- "Beni hatırla" işaretlenirse oturum tarayıcı kapansa da sürer.

---

## API uç noktaları

🔒 işaretli uçlar yönetici oturumu (`Authorization: Bearer <jeton>`) veya `X-API-Key` başlığı ister.

### Sistem
| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/health` | Sunucu ve model durumu |
| GET | `/api/routes` | Hatlar, sıralı duraklar, sefer aralıkları, filo |
| GET | `/api/stops` | Tüm duraklar |
| GET | `/api/vehicles` | Araç tipleri (kapasite, koltuk, yakıt) ve motorin fiyatı |
| GET | `/api/map` | Durak konumları, kapalı durak bilgisi, güzergâhlar, durağa varış süreleri ve duraklar arası yürüme süreleri |
| GET | `/api/context?lat=&lon=` | Saat, takvim, tatil ve 7 günlük saatlik hava tahmini |

### Giriş
| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/api/auth/login` | `{"username","password"}` → oturum jetonu |
| GET | `/api/auth/me` 🔒 | Oturum geçerli mi |
| POST | `/api/auth/logout` | Oturumu kapat |

### Tahmin ve açıklama
| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/api/predict` | Tek durak ve saat için biniş tahmini |
| POST | `/api/predict/batch` | Toplu tahmin |
| POST | `/api/predict/day` | Bir durak için 07:00–22:00 saatlik tahmin |
| POST | `/api/explain` | Tek tahminin SHAP gerekçeleri |
| POST | `/api/explain/global` | Faktör önem düzeyleri (ortalama \|SHAP\|) |

### Planlama
| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/api/optimize/hour` | Bir saat için durak yükü ve filo kararı |
| POST | `/api/optimize/day` | Günlük plan ve aylık yakıt projeksiyonu |
| POST | `/api/schedule/occupancy` | Sefer × durak doluluk matrisi (mevcut ve önerilen) |
| POST | `/api/schedule/hour` | Verilen talep için kalkış dakikaları |
| POST | `/api/schedule/from-scenario` | Tahmin → filo kararı → kalkış çizelgesi |

### Sürekli öğrenme 🔒
| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/api/learn/observe-guarded` | Gözlemleri kaydet; kalıcı değişim varsa modeli güncelle (önerilen) |
| POST | `/api/learn/observe` | Gözlemleri kaydet; hata eşiği aşılırsa güncelle |
| POST | `/api/learn/incremental` | Doğrudan artımlı öğrenme |
| POST | `/api/observations` | Gözlemleri yalnızca kaydet |
| GET | `/api/history/daily` | Günlük gerçekleşen ve tahmin karşılaştırması |
| GET | `/api/drift/state` | Talep değişimi takibi durumu (oturum gerekmez) |
| POST | `/api/drift/reset` | Takip sayaçlarını sıfırla |

### Model yönetimi
| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/model/info` | Sürüm ve metrikler |
| GET | `/api/model/versions` | Kayıtlı sürümler |
| GET | `/api/model/learning-log` | Öğrenme geçmişi |
| POST | `/api/model/reload` 🔒 | Modeli diskten yeniden yükle |
| POST | `/api/model/train` 🔒 | Sıfırdan eğit (v1) |

### Filo 🔒
| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/api/fleet?hat_id=&durum=` | Araçları listele |
| POST | `/api/fleet` | Araç ekle |
| GET | `/api/fleet/{id}` | Araç detayı |
| PATCH | `/api/fleet/{id}` | Araç güncelle |
| DELETE | `/api/fleet/{id}` | Araç sil |

**Örnek istek:**

```bash
curl -X POST http://127.0.0.1:8000/api/schedule/occupancy \
  -H "Content-Type: application/json" \
  -d '{"hat_id":"14A","yon":"gidis","saat":8,"haftanin_gunu":0,"ay":12,
       "universite_durumu":"normal","resmi_tatil":0,"sicaklik_c":1.0,"yagis_orani":0.0}'
```

Alan değerleri:

| Alan | Değerler |
|---|---|
| `hat_id` | `14A`, `14B` |
| `yon` | `gidis` (kampüse), `donus` (merkeze) |
| `universite_durumu` | `normal`, `sinav`, `tatil` |
| `haftanin_gunu` | 0 = Pazartesi … 6 = Pazar |
| `yagis_orani` | Yağış şiddeti, 0–1 (0 = yağış yok) |

---

## Veri dosyaları

### Eğitim verisi: `data/erzincan_14ab_veri.csv`
Her satır: bir tarihte, bir saatte, bir hat ve yön için bir duraktan binen yolcu sayısı.

| Sütun | Açıklama |
|---|---|
| `tarih` | YYYY-AA-GG |
| `durak_id` | D01–D20 |
| `hat_id` | 14A / 14B |
| `yon` | gidis / donus |
| `saat` | 7–22 |
| `haftanin_gunu` | 0–6 |
| `ay` | 1–12 |
| `universite_durumu` | normal / sinav / tatil |
| `resmi_tatil` | 0 / 1 |
| `sicaklik_c` | °C |
| `yagis_orani` | Yağış şiddeti, 0–1 |
| `yolcu_sayisi` | O saatte binen yolcu |

### Gözlem yükleme (panel → Model)
Eğitim verisiyle aynı sütunlar. `tarih` doldurulursa talep değişimi gün bazında değerlendirilir. Paneldeki **Örnek şablonu indir** bağlantısı hazır bir şablon verir.

### Durak listesi: `data/duraklar_14ab.csv`
`durak_id, ad` sütunları zorunludur. İsteğe bağlı sütunlar:
- `enlem`, `boylam`: gerçek durak konumu. Eklenmezse haritada temsili konumlar kullanılır.
- `kapali_durak`: `true` / `false` (kabinli durak). Eklenmezse temsili bir liste kullanılır (`core/constants.py`, `SHELTERED_STOPS_APPROX`).

### Akademik takvim (isteğe bağlı): `data/akademik_takvim.csv`

```csv
baslangic,bitis,durum
2026-09-21,2027-01-08,normal
2027-01-09,2027-01-22,sinav
2027-01-23,2027-02-14,tatil
```

Dosya yoksa temmuz, ağustos ve eylülün ilk yarısı tatil, diğer günler normal eğitim kabul edilir.

### Generator ayarları: `data/generator.py`
- `HEDEF_PIK_SAATLIK = {"14B": 650, "14A": 320}`: normal bir hafta içi günü 08:00'de kampüse gidiş yönünde hatta saatlik toplam biniş. Bütün veri bu hedefe göre ölçeklenir.
- Öğrenci ve kent içi akış profilleri, sınav ve tatil dönemleri, resmi tatiller, aylık sıcaklık ve yağış (MGM).

---

## Yapılandırma

**Kod içindeki ayarlar:**

| Dosya | Ayar | Varsayılan |
|---|---|---|
| `api/config.py` | Yönetici kullanıcı adı ve şifresi | `admin` / `admin123` |
| `core/constants.py` | Hat güzergâhları, sefer aralıkları, hat uzunlukları | 14-B: 8/15 dk, 16,5 km · 14-A: 15/20 dk, 18 km |
| | Filo büyüklüğü | 14-B: 16 araç · 14-A: 12 araç (varsayım) |
| | Araç kapasitesi, koltuk, konfor sınırı, yakıt | Standart: 90 / 32 / 58 / 38 L · Midibüs: 45 / 20 / 30 / 24 L |
| | Motorin fiyatı | 44,50 ₺/L |
| | Ortalama hız, hat sonu bekleme | 18 km/sa, 10 dk |
| | Ek sefer eşiği (konfor sınırı aşımı) | 10 yolcu |
| `ai/constants.py` | Talep değişimi alt eşiği | 3,5 yolcu (etkin eşik: en az 1,5 × modelin hatası) |
| | Artımlı öğrenmede eklenen ağaç, öğrenme hızı | 80 ağaç, 0,08 |

**Ortam değişkenleri (isteğe bağlı):**

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `HACKATHON_DB_PATH` | `data/rota.db` | SQLite dosyası |
| `HACKATHON_TAKVIM` | `data/akademik_takvim.csv` | Akademik takvim dosyası |
| `HACKATHON_DEFAULT_LAT` / `_LON` | `39.7500` / `39.4917` | Hava durumu için Erzincan merkezi |
| `HACKATHON_EXTERNAL_LOOKUPS` | `1` | `0`: hava ve tatil servislerini kapat |
| `HACKATHON_ADMIN_API_KEY` | (yok) | Betikler için `X-API-Key` anahtarı |
| `HACKATHON_TOKEN_TTL_MIN` | `480` | Oturum süresi (dakika) |
| `HACKATHON_CORS_ORIGINS` | `*` | İzin verilen kaynaklar (virgülle ayrılmış) |
| `HACKATHON_MAX_BATCH` | `5000` | Tek istekte en fazla kayıt |
| `HACKATHON_SHAP_SAMPLE` | `500` | Faktör önemi örneklem boyutu |
| `HACKATHON_SERVE_UI` | `1` | `0`: arayüzü sunma, yalnızca API |

---

## Nasıl çalışıyor?

1. **Biniş tahmini.** XGBoost modeli; durak, hat, yön, saat, gün, ay, akademik dönem, resmi tatil, sıcaklık ve yağışa göre o saatte duraktan kaç yolcunun bineceğini tahmin eder.

2. **Araç içi yük.** Duraklar güzergâh sırasıyla dolaşılır. Her durakta tahmini binenler eklenir, inenler çıkarılır: kampüse gidişte %6, merkeze dönüşte %16. Böylece saatlik araç içi birikim bulunur.

3. **Sefer başına dağılım.** Yolcular saat içine eşit yayılmaz; ders ve mesai zili öncesi yığılma olur. Saatlik yük, bu geliş eğrisine göre seferlere paylaştırılır; en kalabalık seferin yükü buradan çıkar. Yolcu sayfası, yönetim paneli ve optimizer aynı hesabı kullanır.

4. **Doluluk seviyesi** (standart otobüs):

   | Seviye | Koşul |
   |---|---|
   | Oturacak yer var | ≤ 32 yolcu |
   | Ayakta | 33–58 yolcu |
   | Çok kalabalık | 59–90 yolcu |
   | Araç dolu | > 90 yolcu |

5. **Önerilen plan.**
   - Önce yalnızca kalkış dakikalarını kaydırmak denenir.
   - Yolcu durakta kalıyorsa ya da konfor sınırı 10 kişiden fazla aşılıyorsa, filonun izin verdiği kadar ek sefer eklenir. Saatlik en fazla sefer = araç sayısı × 60 / tur süresi.
   - Sakin saatlerde, en kalabalık sefer 30 yolcuyu geçmiyorsa midibüs önerilir.
   - Otobüsler sekmesine kayıtlı ve bakımda olmayan araç sayısı mevcut tarifeyi çalıştırmaya yetiyorsa, filo sınırı olarak o sayı kullanılır; yetmiyorsa kaydın eksik olduğu varsayılıp varsayılan filo alınır.

6. **Sürekli öğrenme.**
   - Yüklenen gözlemler o anki tahminle karşılaştırılır.
   - Sapma tek bir günde görülüyorsa geçici kabul edilir.
   - Birden fazla günde aynı yönde sürüyorsa, uç değerler ayıklanıp mevcut modelin üzerine yeni ağaçlar eklenir.
   - Eski verinin unutulmadığı, ayrılmış bir eski veri örneği üzerinde kontrol edilir.

---

## Varsayımlar ve sınırlamalar

- **Veri sentetiktir.** Model, generator'daki kuralları öğrenir. Gerçek bilet verisiyle doğrulanmamıştır.
- **Model başarısı iyimserdir.** Eğitim ve test verisi rastgele bölünür; zamana göre bölmeyle ölçülen başarı daha düşük olabilir.
- **Gerçek bilet verisi pikte talebi eksik gösterir.** Araç dolduğunda binemeyen yolcu kaydedilmez. Gerçek veriye geçildiğinde bu sansür dikkate alınmalıdır.
- **Varsayımsal değerler:** 14-A'nın güzergâhı, sefer aralığı ve filosu (12 araç); koltuk sayıları (32 ve 20); ara duraklardaki iniş oranları (%6 ve %16); ortalama hız (18 km/sa); durak konumları ve kapalı durak listesi (temsili).
- **Varış ve yürüme süreleri yaklaşıktır.** Otobüsün durağa varışı, hat uzunluğu ve ortalama hızdan, durak arası mesafeye göre hesaplanır; trafik dikkate alınmaz. Duraklar arası yürüme süresi kuş uçuşu mesafe × 1,3 ve 80 m/dk ile tahmin edilir.
- **Araç tipi yön bazında seçilir.** Aynı saatte bir yön için midibüs, diğeri için standart otobüs önerilebilir.
- **Günlük plan tek hava değeri kullanır.** Tablo, seçili saatin sıcaklık ve yağışını bütün güne uygular.
- **Güvenlik demo düzeyindedir.** Şifre kodda sabittir; veritabanı SQLite'tır; HTTPS yoktur.

---

## Testler

```bash
pytest tests/test_api.py
```

Testler geçici bir dizinde boş bir veritabanıyla çalışır. Proje verisinden modeli eğitir ve şunları kontrol eder:
- tahmin, açıklama, planlama ve doluluk uçları;
- giriş, oturum ve yetki;
- araç kayıtları ve gözlem yükleme;
- sürekli öğrenme ve talep değişimi koruması;
- filo sınırı ve hesapların tutarlılığı;
- hava ve tatil servisleri (sahte yanıtlarla).

Gerçek `models/` klasörüne ve `data/rota.db` dosyasına dokunmazlar.

---

## Sorun giderme

| Sorun | Çözüm |
|---|---|
| `Model dosyası bulunamadı` | `python data/generator.py` ve `python -m hackathon.ai.train` çalıştırın veya paneldeki **Sıfırdan eğit** düğmesini kullanın. |
| `ModuleNotFoundError: hackathon` | `pip install -e .` çalıştırın veya `PYTHONPATH=src` ayarlayın. |
| Sayfa eski görünüyor | Tarayıcıda `Ctrl+Shift+R` ile önbelleksiz yenileyin. |
| Girişten sonra tekrar giriş sayfası açılıyor | Uyarı mesajını okuyun. `Ctrl+Shift+R` yapın; sunucuyu proje kökünden başlattığınızdan emin olun. |
| Hava durumu gelmiyor | İnternet bağlantısını kontrol edin. Gerekirse sıcaklık ve yağışı elle girin. |
| Harita görünmüyor | Leaflet ve OpenStreetMap için internet bağlantısı gerekir. |
| Testlerde `httpx` uyarısı | Starlette'in yeni sürümü `httpx2` önerir; uyarı zararsızdır, `pip install httpx2` ile giderilebilir. |
| Veri ölçeği değişti, sapma uyarıları anlamsız | Generator'ı değiştirdikten sonra modeli yeniden eğitin ve `data/rota.db` dosyasını silin. |
=======
# ANTİ-MÜHENDİSLER

**Hackathon'26 · Takım 14**
GDG on Campus Erzincan Binali Yıldırım Üniversitesi · 14 Aralık 2026

## Proje
_Proje adı ve kısa açıklama buraya._

## Takım
- 

## Çalıştırma
_Kurulum ve çalıştırma adımları buraya._
>>>>>>> 1e7d2ccad8c1f5dc5fa12dd6cc6ebb46ac5c3d86

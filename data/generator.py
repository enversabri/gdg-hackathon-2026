"""
Erzincan 14-A / 14-B üniversite hatları — SENTETİK (sahte) yolcu verisi.

Bir satır = bir tarih, saat, hat, yön ve durak için o saatte binen yolcu sayısı.
Çıktı: erzincan_14ab_veri.csv (100.000 satır) ve duraklar_14ab.csv

Gerçek kaynaklardan alınanlar:
  * 14-B: Merkez - Yalnızbağ Yerleşkesi, 07:00-22:30, hafta içi 8 dk, hafta sonu
    15 dk aralık, 16 araç (Erzincan Belediyesi 14-B hat haritası).
  * Güzergâh mahalleleri: belediyenin 14-B haritasından okunan mahalle adları.
  * Aylık ortalama sıcaklık ve yağışlı gün sayısı: MGM Erzincan istatistikleri.
  * 2025 resmi tatilleri ve dini bayramlar.
Varsayım olanlar:
  * 14-A'nın güzergâhı ve sefer aralığı (internette yayımlanmış değil).
  * EBYÜ 2025 sınav ve tatil tarihleri (tipik YÖK takvimine göre).
  * Talep katsayıları ve hat başına pik saat yolcu hedefi (HEDEF_PIK_SAATLIK).

Ölçek kalibrasyonu:
  Talep, keyfi bir çarpan yerine gözlemlenebilir bir hedefe göre ölçeklenir:
  "Normal eğitim dönemi, hafta içi 08:00-09:00, kampüse gidiş yönünde hatta
  saatte toplam kaç yolcu biner?" (HEDEF_PIK_SAATLIK). Diğer tüm saat, yön,
  gün ve hava koşulları profillerle bu noktaya göre oranlanır.
  14-B: 16 araç, 8 dk aralık -> saatte ~7-8 sefer x 90 kişi. Hedef 650 yolcu,
  ders zili yığılmasıyla pik seferlerin dolmasına yol açar.
  14-A: 15 dk aralık -> saatte 4 sefer. Hedef 320 yolcu.

Kullanım:  python data/generator.py [--satir 100000] [--tohum 42]
"""
import argparse
import csv
import datetime as dt
import math
import random
from pathlib import Path

BURASI = Path(__file__).resolve().parent

# ---------------------------------------------------------------- DURAKLAR
# id: (ad, tip, büyüklük)
DURAKLAR = {
    "D01": ("Yalnızbağ Yerleşkesi (EBYÜ)", "kampus", 3.0),
    "D02": ("Yalnızbağ Mah.",               "konut",  0.5),
    "D03": ("Ergenekon Mah.",               "konut",  1.0),
    "D04": ("Bahçelievler Mah.",            "konut",  1.1),
    "D05": ("İnönü Mah.",                   "konut",  1.0),
    "D06": ("Halitpaşa Mah.",               "konut",  0.9),
    "D07": ("Kızılay Mah.",                 "merkez", 1.3),
    "D08": ("Dörtyol (Merkez)",             "merkez", 2.0),
    "D09": ("Atatürk Mah.",                 "konut",  1.0),
    "D10": ("Cumhuriyet Mah.",              "merkez", 1.2),
    "D11": ("Yeni Mah.",                    "konut",  0.9),
    "D12": ("Başbağlar Mah.",               "konut",  1.0),
    "D13": ("Mimar Sinan Mah.",             "konut",  0.9),
    "D14": ("Taksim Mah.",                  "konut",  0.8),
    "D15": ("Karaağaç Mah.",                "konut",  1.0),
    "D16": ("Gülabibey Mah.",               "konut",  0.9),
    "D17": ("Fatih Mah.",                   "konut",  1.0),
    "D18": ("İzzetpaşa Mah.",               "konut",  0.9),
    "D19": ("Akşemsettin Mah.",             "konut",  0.8),
    "D20": ("Yavuz Selim Mah.",             "konut",  0.9),
}

# Durak sırası: kampüsten şehre doğru (dönüş yönü). Gidiş = ters sıra.
HATLAR = {
    # 14-B: belediye haritasındaki güzergâh (ana cadde + merkez döngüsü)
    "14B": dict(duraklar=["D01", "D02", "D03", "D04", "D05", "D06", "D07",
                          "D09", "D10", "D11", "D12"],
                aralik_ici=8, aralik_sonu=15),
    # 14-A: VARSAYIM (Dörtyol üzerinden güney mahalleleri)
    "14A": dict(duraklar=["D01", "D02", "D13", "D14", "D07", "D08", "D15",
                          "D16", "D17", "D18", "D19", "D20"],
                aralik_ici=15, aralik_sonu=20),
}
SERVIS_SAATLERI = range(7, 23)  # 07:00 - 22:30

# ---------------------------------------------------------------- PROFİLLER
# Öğrenci akışı (saat 7..22)
OGR_KAMPUSE = dict(zip(SERVIS_SAATLERI, [2.2, 2.6, 1.6, 1.2, 1.0, 1.0, 1.0, 0.8,
                                         0.6, 0.6, 0.6, 0.5, 0.4, 0.35, 0.3, 0.2]))
OGR_KAMPUSTEN = dict(zip(SERVIS_SAATLERI, [0.1, 0.2, 0.4, 0.7, 0.9, 1.6, 1.4, 1.3,
                                           1.8, 2.4, 2.6, 1.6, 0.9, 0.6, 0.4, 0.25]))
# Kent içi genel akış: mesai giriş (07-08) ve çıkış (17-18) pikleri, öğle hareketliliği
SEHIR = dict(zip(SERVIS_SAATLERI, [1.6, 1.8, 1.0, 0.8, 0.9, 1.1, 1.0, 0.9,
                                   1.1, 1.4, 1.8, 1.5, 0.9, 0.6, 0.4, 0.2]))
OGRENCI_PAYI = 0.7

# Normal eğitim dönemi, hafta içi 08:00-09:00, kampüse gidiş: hatta saatlik toplam biniş.
# Bu değerler varsayımdır; gerçek bilet verisi geldiğinde güncelleyin.
HEDEF_PIK_SAATLIK = {"14B": 650, "14A": 320}

# ---------------------------------------------------------------- TAKVİM 2025
D = dt.date


def gunler(a, b):
    while a <= b:
        yield a
        a += dt.timedelta(days=1)


RESMI_TATIL = {
    D(2025, 1, 1), D(2025, 3, 30), D(2025, 3, 31), D(2025, 4, 1), D(2025, 4, 23),
    D(2025, 5, 1), D(2025, 5, 19), D(2025, 6, 6), D(2025, 6, 7), D(2025, 6, 8),
    D(2025, 6, 9), D(2025, 7, 15), D(2025, 8, 30), D(2025, 10, 29),
}
UNI_TATIL = set(gunler(D(2025, 1, 18), D(2025, 2, 16))) | set(gunler(D(2025, 6, 28), D(2025, 9, 21)))
UNI_SINAV = (set(gunler(D(2025, 1, 6), D(2025, 1, 17))) | set(gunler(D(2025, 4, 7), D(2025, 4, 18)))
             | set(gunler(D(2025, 6, 2), D(2025, 6, 13))) | set(gunler(D(2025, 6, 23), D(2025, 6, 27)))
             | set(gunler(D(2025, 11, 10), D(2025, 11, 21))))


def universite_durumu(g):
    if g in UNI_TATIL:
        return "tatil"
    if g in UNI_SINAV:
        return "sinav"
    return "normal"


# ---------------------------------------------------------------- HAVA (MGM)
AY_ORT_T = [-2.8, -1.1, 4.1, 10.7, 15.6, 19.9, 23.8, 24.0, 19.2, 12.5, 5.7, -0.1]
AY_YAGISLI_GUN = [9.39, 8.80, 11.45, 12.67, 13.96, 8.77, 3.36, 2.41, 4.24, 8.14, 8.35, 9.37]
AY_GENLIK = [4.5, 5.0, 5.5, 6.5, 7.0, 8.0, 8.5, 8.5, 8.0, 7.0, 5.5, 4.5]  # gün içi yarım genlik


def hava_uret(rng):
    """{(tarih, saat): (sicaklik_c, yagis_orani)}"""
    sonuc, anomali, dun_yagisli = {}, 0.0, False
    for g in gunler(D(2025, 1, 1), D(2025, 12, 31)):
        ay = g.month - 1
        ay_gun = (D(2025 + (ay == 11), (ay + 1) % 12 + 1, 1) - D(2025, ay + 1, 1)).days
        p = AY_YAGISLI_GUN[ay] / ay_gun
        yagisli = rng.random() < (min(0.9, p * 1.8) if dun_yagisli else p * 0.75)
        dun_yagisli = yagisli
        anomali = 0.75 * anomali + rng.gauss(0, 2.3)
        yagis_saatleri = {}
        if yagisli:
            bas, uz = rng.randrange(24), rng.randint(3, 12)
            siddet = min(1.0, rng.expovariate(1 / 0.35))
            for k in range(uz):
                yagis_saatleri[(bas + k) % 24] = round(min(1.0, max(0.05, siddet * rng.uniform(0.5, 1.4))), 2)
        for h in range(24):
            t = AY_ORT_T[ay] + anomali + AY_GENLIK[ay] * math.cos(2 * math.pi * (h - 15) / 24) + rng.gauss(0, 0.6)
            y = yagis_saatleri.get(h, 0.0)
            if y:
                t -= 1.5
            sonuc[(g, h)] = (round(max(-20.0, min(40.0, t)), 1), y)
    return sonuc


# ---------------------------------------------------------------- TALEP
def beklenen_lam(g, h, hat, yon, sira, n, durak_id, uni, tatil, t, y):
    """Gürültüsüz beklenen biniş (ölçek = 1)."""
    _, tip, buy = DURAKLAR[durak_id]
    hg = g.weekday()  # 0: Pzt
    # öğrenci akışı
    if tip == "kampus":
        profil, k = OGR_KAMPUSTEN, (1.0 if yon == "donus" else 0.0)
    else:
        profil, k = OGR_KAMPUSE, (1.0 if yon == "gidis" else 0.3)
    ogr = k * profil[h]
    if uni == "sinav":  # sınavda gün içine daha düz yayılır, toplam biraz azalır
        ogr = 0.9 * (0.6 * ogr + 0.4 * k * sum(profil.values()) / len(profil))
    elif uni == "tatil":
        ogr *= 0.12
    ogr *= {5: 0.45, 6: 0.3}.get(hg, 1.0)
    if hg == 4 and yon == "donus" and 13 <= h <= 15:
        ogr *= 1.25  # Cuma erken dönüş
    if tatil:
        ogr *= 0.1
    # kent içi akış
    sehir = SEHIR[h] * {5: 0.75, 6: 0.6}.get(hg, 1.0)
    if tatil:
        sehir *= 0.5
    if g.month in (7, 8):
        sehir *= 0.9
    lam = buy * (OGRENCI_PAYI * ogr + (1 - OGRENCI_PAYI) * sehir)
    # yön sonuna yaklaşan durakta binen azalır
    kalan = (n - 1 - sira) / (n - 1)
    lam *= math.sqrt(kalan)
    # hava
    if t < 0:
        lam *= 1 + min(0.25, 0.012 * -t)
    elif t > 28:
        lam *= 0.92
    lam *= 1 + 0.25 * y
    if y > 0.8 and t < 0:
        lam *= 0.95
    return lam


def kalibrasyon():
    """Her hat için HEDEF_PIK_SAATLIK'a ulaştıran ölçek çarpanı."""
    ref_gun = D(2025, 3, 3)  # Pazartesi, normal eğitim günü, tatil değil
    olcek = {}
    for hat, bilgi in HATLAR.items():
        sira_liste = bilgi["duraklar"][::-1]  # gidiş
        n = len(sira_liste)
        toplam = sum(
            beklenen_lam(ref_gun, 8, hat, "gidis", sira, n, d, "normal", False, 10.0, 0.0)
            for sira, d in enumerate(sira_liste[:-1])
        )
        olcek[hat] = HEDEF_PIK_SAATLIK[hat] / toplam
    return olcek


OLCEK = kalibrasyon()


def talep(rng, g, h, hat, yon, sira, n, durak_id, uni, tatil, t, y):
    lam = OLCEK[hat] * beklenen_lam(g, h, hat, yon, sira, n, durak_id, uni, tatil, t, y)
    # aşırı yayılım (gamma-Poisson)
    lam *= rng.gammavariate(8, 1 / 8)
    return poisson(rng, lam)


def poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam < 30:
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= L:
                return k
            k += 1
    return max(0, round(rng.gauss(lam, math.sqrt(lam))))


# ---------------------------------------------------------------- ANA
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--satir", type=int, default=100_000)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--cikti", default=str(BURASI / "erzincan_14ab_veri.csv"))
    a = ap.parse_args()
    rng = random.Random(a.tohum)
    hava = hava_uret(rng)

    # Tüm olası (tarih, saat, hat, yön, durak) birleşimleri; son durakta binen olmaz
    adaylar = []
    for g in gunler(D(2025, 1, 1), D(2025, 12, 31)):
        for h in SERVIS_SAATLERI:
            for hat, bilgi in HATLAR.items():
                for yon in ("gidis", "donus"):
                    sira_liste = bilgi["duraklar"] if yon == "donus" else bilgi["duraklar"][::-1]
                    n = len(sira_liste)
                    for sira, d in enumerate(sira_liste[:-1]):
                        adaylar.append((g, h, hat, yon, sira, n, d))
    if a.satir > len(adaylar):
        raise SystemExit(f"En fazla {len(adaylar)} satır üretilebilir.")
    secilen = sorted(rng.sample(adaylar, a.satir), key=lambda r: (r[0], r[1], r[2], r[3], r[4]))

    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tarih", "durak_id", "hat_id", "yon", "saat", "haftanin_gunu", "ay",
                    "universite_durumu", "resmi_tatil", "sicaklik_c", "yagis_orani", "yolcu_sayisi"])
        for g, h, hat, yon, sira, n, d in secilen:
            t, y = hava[(g, h)]
            uni = universite_durumu(g)
            tatil = g in RESMI_TATIL
            w.writerow([g.isoformat(), d, hat, yon, h, g.weekday(), g.month, uni, int(tatil),
                        t, y, talep(rng, g, h, hat, yon, sira, n, d, uni, tatil, t, y)])

    with open(BURASI / "duraklar_14ab.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["durak_id", "ad", "tip", "hatlar"])
        for d, (ad, tip, _) in DURAKLAR.items():
            w.writerow([d, ad, tip, "/".join(h for h, b in HATLAR.items() if d in b["duraklar"])])
    print(f"{a.satir:,} satır yazıldı: {a.cikti}")
    print("Ölçek çarpanları:", {h: round(v, 2) for h, v in OLCEK.items()})


if __name__ == "__main__":
    main()
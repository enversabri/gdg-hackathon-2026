"""Yönetim komutları.

  python manage.py create-user KULLANICI            # şifre sorulur
  python manage.py import-observations dosya.csv    # gerçek yolcu sayımı
  python manage.py demo-data                        # YALNIZCA deneme: örnek araç ve geçmiş yükler

CSV başlığı: ts,line,direction,stop_id,passengers,boardings,temperature,rain,calendar,holiday
  ts=2026-12-10T08:00:00  line=14A|14B  direction=go|back  stop_id=D01..D20  calendar=normal|exam|holiday
"""
import csv
import getpass
import sys
from datetime import datetime

from app import config as C
from app.db import connect, init_db
from app.security import hash_password


def create_user(name: str):
    pw = getpass.getpass("Şifre: ")
    if len(pw) < 8 or pw != getpass.getpass("Şifre (tekrar): "):
        sys.exit("Şifre en az 8 karakter olmalı ve eşleşmeli.")
    salt, h = hash_password(pw)
    con = connect()
    con.execute("INSERT OR REPLACE INTO users VALUES(?,?,?)", (name, salt, h))
    con.commit()
    print("Kaydedildi:", name)


def import_observations(path: str):
    con = connect()
    stops = {r[0] for r in con.execute("SELECT id FROM stops")}
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            try:
                ts = datetime.fromisoformat(r["ts"])
                assert r["stop_id"] in stops and r["line"] in C.LINES and r["direction"] in ("go", "back")
                num = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
                out.append((ts.isoformat(), r["line"], r["direction"], r["stop_id"], int(r["passengers"]),
                            int(r["boardings"]) if r.get("boardings") else None, ts.hour, ts.weekday(), ts.month,
                            num("temperature"), num("rain"), r.get("calendar") or "normal", int(r.get("holiday") or 0)))
            except Exception as e:
                sys.exit(f"Satır {i} hatalı ({e!r}); hiçbir kayıt eklenmedi.")
    con.executemany("INSERT INTO observations(ts,line,direction,stop_id,passengers,boardings,hour,dow,month,"
                    "temperature,rain,calendar,holiday) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", out)
    con.commit()
    print(len(out), "kayıt eklendi")


def demo_data():
    con = connect()
    veh = [("01", "24 ABC 101", "14A", "Standart", "Sürücü A", 2021, 186400, 72, "2027-01-18", "Seferde", 72),
           ("02", "24 ABC 102", "14A", "Standart", "Sürücü B", 2020, 231900, 46, "2026-12-22", "Seferde", 54),
           ("03", "24 ABC 103", "14A", "Midibüs", "Sürücü C", 2023, 74200, 88, "2027-02-09", "Beklemede", 0),
           ("04", "24 ABC 104", "14B", "Standart", "Sürücü D", 2019, 278500, 35, "2026-12-28", "Seferde", 31),
           ("05", "24 ABC 105", "14B", "Midibüs", "Sürücü E", 2022, 112700, 63, "2027-01-15", "Seferde", 28),
           ("06", "24 ABC 106", "14B", "Standart", "Sürücü F", 2018, 321300, 20, None, "Bakımda", 0)]
    con.executemany("INSERT OR REPLACE INTO vehicles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(a, b, c, d, C.CAPACITY[d], e, f, g, h, i, j, k) for a, b, c, d, e, f, g, h, i, j, k in veh])
    days = [("2026-12-07", 4120, 6, 84, "D12"), ("2026-12-08", 4380, 7, 79, "D12"), ("2026-12-09", 4250, 6, 82, "D11"),
            ("2026-12-10", 4610, 8, 71, "D12"), ("2026-12-11", 4890, 9, 66, "D13"), ("2026-12-12", 2140, 1, 118, "D05"),
            ("2026-12-13", 1760, 0, 126, "D04")]
    con.executemany("INSERT OR REPLACE INTO daily_stats VALUES(?,?,?,?,?)", days)
    con.commit()
    print("Deneme verisi yüklendi (gerçek veri değildir).")


if __name__ == "__main__":
    init_db()
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "create-user":
        create_user(a[1])
    elif len(a) == 2 and a[0] == "import-observations":
        import_observations(a[1])
    elif a == ["demo-data"]:
        demo_data()
    else:
        print(__doc__)

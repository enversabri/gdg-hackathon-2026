"""
SQLite veri katmanı (ek bağımlılık yok; Python standart kütüphanesi).

Tablolar:
    araclar   -> Filo kayıtları (plaka, hat, araç tipi, durum, sürücü, km, yakıt, bakım)
    gozlemler -> Sahadan gelen gerçekleşmiş biniş sayıları + o anki model tahmini
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS araclar (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    plaka         TEXT    NOT NULL UNIQUE,
    hat_id        TEXT    NOT NULL,
    arac_tipi     TEXT    NOT NULL CHECK (arac_tipi IN ('midibus', 'standard')),
    durum         TEXT    NOT NULL DEFAULT 'beklemede'
                          CHECK (durum IN ('seferde', 'beklemede', 'bakimda')),
    surucu        TEXT,
    model_yili    INTEGER,
    kilometre     INTEGER,
    yakit_pct     INTEGER,
    sonraki_bakim TEXT,
    olusturma     TEXT    NOT NULL,
    guncelleme    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS gozlemler (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    tarih             TEXT    NOT NULL,
    saat              INTEGER NOT NULL,
    durak_id          TEXT    NOT NULL,
    hat_id            TEXT    NOT NULL,
    yon               TEXT    NOT NULL,
    universite_durumu TEXT,
    haftanin_gunu     INTEGER,
    ay                INTEGER,
    resmi_tatil       INTEGER,
    sicaklik_c        REAL,
    yagis_orani       REAL,
    yolcu_sayisi      REAL    NOT NULL,
    tahmin            REAL,
    model_versiyon    INTEGER,
    kaynak            TEXT,
    olusturma         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_gozlemler_tarih ON gozlemler (tarih);
CREATE INDEX IF NOT EXISTS ix_gozlemler_hat   ON gozlemler (hat_id, tarih);
"""

VEHICLE_FIELDS = (
    "plaka", "hat_id", "arac_tipi", "durum", "surucu",
    "model_yili", "kilometre", "yakit_pct", "sonraki_bakim",
)


class DuplicatePlate(Exception):
    """Aynı plaka ile ikinci araç eklenmeye çalışıldı."""


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _db_value(value: Any) -> Any:
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # ARAÇLAR
    # ------------------------------------------------------------------
    def list_vehicles(self, hat_id: str | None = None, durum: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM araclar WHERE 1=1", []
        if hat_id:
            sql += " AND hat_id = ?"
            args.append(hat_id)
        if durum:
            sql += " AND durum = ?"
            args.append(durum)
        sql += " ORDER BY hat_id, plaka"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, args)]

    def get_vehicle(self, vehicle_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM araclar WHERE id = ?", (vehicle_id,)).fetchone()
        return dict(row) if row else None

    def create_vehicle(self, data: dict[str, Any]) -> dict[str, Any]:
        values = {k: _db_value(data.get(k)) for k in VEHICLE_FIELDS}
        now = _now()
        cols = ", ".join([*values, "olusturma", "guncelleme"])
        marks = ", ".join(["?"] * (len(values) + 2))
        try:
            with self.connect() as conn:
                cur = conn.execute(
                    f"INSERT INTO araclar ({cols}) VALUES ({marks})",
                    [*values.values(), now, now],
                )
                new_id = cur.lastrowid
        except sqlite3.IntegrityError as exc:
            if "plaka" in str(exc):
                raise DuplicatePlate(values["plaka"]) from exc
            raise
        return self.get_vehicle(new_id)  # type: ignore[return-value]

    def update_vehicle(self, vehicle_id: int, data: dict[str, Any]) -> dict[str, Any] | None:
        changes = {k: _db_value(v) for k, v in data.items() if k in VEHICLE_FIELDS}
        if not changes:
            return self.get_vehicle(vehicle_id)
        assignments = ", ".join(f"{k} = ?" for k in changes)
        try:
            with self.connect() as conn:
                cur = conn.execute(
                    f"UPDATE araclar SET {assignments}, guncelleme = ? WHERE id = ?",
                    [*changes.values(), _now(), vehicle_id],
                )
                if cur.rowcount == 0:
                    return None
        except sqlite3.IntegrityError as exc:
            if "plaka" in str(exc):
                raise DuplicatePlate(changes.get("plaka")) from exc
            raise
        return self.get_vehicle(vehicle_id)

    def delete_vehicle(self, vehicle_id: int) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM araclar WHERE id = ?", (vehicle_id,)).rowcount > 0

    # ------------------------------------------------------------------
    # SAHA GÖZLEMLERİ
    # ------------------------------------------------------------------
    def add_observations(
        self,
        records: list[dict[str, Any]],
        predictions: list[int | float],
        model_version: int | None,
        source: str,
    ) -> int:
        today = dt.date.today().isoformat()
        now = _now()
        rows = [
            (
                str(r.get("tarih") or today), int(r["saat"]), r["durak_id"], r["hat_id"], r["yon"],
                r.get("universite_durumu"), r.get("haftanin_gunu"), r.get("ay"), r.get("resmi_tatil"),
                r.get("sicaklik_c"), r.get("yagis_orani"), float(r["yolcu_sayisi"]),
                float(p), model_version, source, now,
            )
            for r, p in zip(records, predictions)
        ]
        with self.connect() as conn:
            conn.executemany(
                """INSERT INTO gozlemler (tarih, saat, durak_id, hat_id, yon, universite_durumu,
                   haftanin_gunu, ay, resmi_tatil, sicaklik_c, yagis_orani, yolcu_sayisi, tahmin,
                   model_versiyon, kaynak, olusturma) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                rows,
            )
        return len(rows)

    def daily_history(self, days: int = 14, hat_id: str | None = None) -> list[dict[str, Any]]:
        where, args = "", []
        if hat_id:
            where, args = "WHERE hat_id = ?", [hat_id]
        with self.connect() as conn:
            daily = [
                dict(r)
                for r in conn.execute(
                    f"""SELECT tarih, COUNT(*) AS kayit, SUM(yolcu_sayisi) AS gozlenen,
                               SUM(tahmin) AS tahmin, AVG(ABS(yolcu_sayisi - tahmin)) AS mae
                        FROM gozlemler {where}
                        GROUP BY tarih ORDER BY tarih DESC LIMIT ?""",
                    [*args, days],
                )
            ]
            if not daily:
                return []
            dates = [d["tarih"] for d in daily]
            marks = ",".join("?" * len(dates))
            busiest: dict[str, tuple[str, float]] = {}
            for r in conn.execute(
                f"""SELECT tarih, durak_id, SUM(yolcu_sayisi) AS toplam FROM gozlemler
                    WHERE tarih IN ({marks}) {"AND hat_id = ?" if hat_id else ""}
                    GROUP BY tarih, durak_id""",
                [*dates, *args],
            ):
                if r["tarih"] not in busiest or r["toplam"] > busiest[r["tarih"]][1]:
                    busiest[r["tarih"]] = (r["durak_id"], r["toplam"])
        for d in daily:
            d["gozlenen"] = round(d["gozlenen"] or 0, 1)
            d["tahmin"] = round(d["tahmin"] or 0, 1)
            d["mae"] = round(d["mae"], 2) if d["mae"] is not None else None
            d["en_yogun_durak"], d["en_yogun_durak_yolcu"] = busiest.get(d["tarih"], (None, None))
        return list(reversed(daily))

    def observation_count(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM gozlemler").fetchone()[0])

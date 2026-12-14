import sqlite3
from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS stops(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, seq INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS vehicles(
  id TEXT PRIMARY KEY, plate TEXT UNIQUE NOT NULL, line TEXT NOT NULL,
  type TEXT NOT NULL CHECK(type IN ('Standart','Midibüs')), capacity INTEGER NOT NULL,
  driver TEXT, model_year INTEGER, km INTEGER NOT NULL DEFAULT 0,
  fuel_pct INTEGER NOT NULL DEFAULT 0, next_service TEXT,
  status TEXT NOT NULL DEFAULT 'Beklemede' CHECK(status IN ('Seferde','Beklemede','Bakımda')),
  passengers INTEGER NOT NULL DEFAULT 0);

-- passengers: durak çıkışında araçtaki yolcu sayısı (bilet/APC/AVL verisi)
CREATE TABLE IF NOT EXISTS observations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, line TEXT NOT NULL,
  direction TEXT NOT NULL CHECK(direction IN ('go','back')),
  stop_id TEXT NOT NULL REFERENCES stops(id), passengers INTEGER NOT NULL, boardings INTEGER,
  hour INTEGER NOT NULL, dow INTEGER NOT NULL, month INTEGER NOT NULL,
  temperature REAL, rain REAL, calendar TEXT NOT NULL DEFAULT 'normal',
  holiday INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_obs_bucket ON observations(line, direction, hour, calendar, holiday, stop_id);

CREATE TABLE IF NOT EXISTS daily_stats(
  date TEXT PRIMARY KEY, passengers INTEGER NOT NULL, extra_trips INTEGER NOT NULL DEFAULT 0,
  fuel_saved_l REAL NOT NULL DEFAULT 0, peak_stop TEXT);

CREATE TABLE IF NOT EXISTS users(
  username TEXT PRIMARY KEY, salt BLOB NOT NULL, pw_hash BLOB NOT NULL);
"""


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(C.DB_PATH, timeout=10, check_same_thread=False)  # istek başına tek bağlantı
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init_db() -> None:
    con = connect()
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT OR IGNORE INTO stops(id,name,seq) VALUES(?,?,?)",
        [(f"D{i:02d}", f"D{i:02d}", i) for i in range(1, C.STOP_COUNT + 1)],
    )
    con.commit()
    con.close()


def get_db():
    con = connect()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

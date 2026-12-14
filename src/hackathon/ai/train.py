import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .constants import (
    CAT_COLS,
    DEFAULT_CSV_PATH,
    DRIFT_MAE_THRESHOLD,
    FEATURES,
    INCREMENTAL_LR,
    INCREMENTAL_TREES,
    LEARNING_LOG_PATH,
    META_PATH,
    MODEL_DIR,
    MODEL_PATH,
    NEW_DATA_SAMPLE_WEIGHT,
    NUM_COLS,
    REPLAY_BUFFER_MAX_ROWS,
    REPLAY_BUFFER_PATH,
    TARGET,
    VERSIONS_DIR,
)


# ==============================================================================
# YARDIMCI FONKSİYONLAR
# ==============================================================================
def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Gerçek yolcu sayısının 0 olduğu sakin saatlerde sıfıra bölme hatasını
    önleyerek Ortalama Mutlak Yüzde Hata (MAPE) hesaplar.
    """
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _encode_features(
    df: pd.DataFrame, categories: dict[str, list[Any]]
) -> pd.DataFrame:
    """
    DataFrame sütunlarını kayıtlı kategori şeması ve sayısal tiplerle
    birebir uyumlu hale getirir.
    """
    missing_cols = set(FEATURES) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Veride eksik özellik sütunları var: {missing_cols}")

    X = df[FEATURES].copy()
    for col in CAT_COLS:
        X[col] = pd.Categorical(X[col], categories=categories[col])
    for col in NUM_COLS:
        X[col] = pd.to_numeric(X[col], errors="raise")
    return X


def _append_learning_log(entry: dict[str, Any]) -> None:
    """Yapay zekanın her öğrenme adımını zaman damgasıyla learning_log.json'a kaydeder."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if LEARNING_LOG_PATH.exists():
        logs = json.loads(LEARNING_LOG_PATH.read_text(encoding="utf-8"))
    else:
        logs = []
    logs.append(entry)
    LEARNING_LOG_PATH.write_text(
        json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _update_replay_buffer(
    new_df: pd.DataFrame, max_rows: int = REPLAY_BUFFER_MAX_ROWS
) -> None:
    """
    Experience Replay (Deneyim Tekrarı) havuzunu günceller.
    Eski örneklerin bir kısmını korurken yeni gelen gerçek verileri havuza ekler;
    böylece model yeni duruma adapte olurken geçmiş mevsim/tatil kurallarını unutmaz.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    clean_new = new_df[FEATURES + [TARGET]].copy()

    if REPLAY_BUFFER_PATH.exists():
        old_buf = pd.read_csv(REPLAY_BUFFER_PATH)
        combined = pd.concat([old_buf, clean_new], ignore_index=True)
        if len(combined) > max_rows:
            keep_old = max(0, max_rows - len(clean_new))
            if keep_old > 0 and len(old_buf) > keep_old:
                sampled_old = old_buf.sample(n=keep_old, random_state=42)
                combined = pd.concat([sampled_old, clean_new], ignore_index=True)
            else:
                combined = combined.tail(max_rows).reset_index(drop=True)
    else:
        combined = clean_new.sample(
            n=min(len(clean_new), max_rows), random_state=42
        ).reset_index(drop=True)

    combined.to_csv(REPLAY_BUFFER_PATH, index=False)


# ==============================================================================
# 1. TEMEL MODEL EĞİTİMİ (BASE TRAINING — V1)
# ==============================================================================
def train_model(csv_path: str | Path = DEFAULT_CSV_PATH) -> dict[str, Any]:
    """
    Tarihsel veri setinden temel XGBoost modelini (v1) eğitir,
    Experience Replay hafıza tamponunu oluşturur ve ilk öğrenme kaydını yazar.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")

    df = pd.read_csv(path)
    missing_cols = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV dosyasında eksik sütunlar var: {missing_cols}")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)

    categories: dict[str, list[Any]] = {}
    for col in CAT_COLS:
        X[col] = X[col].astype("category")
        categories[col] = X[col].cat.categories.tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        early_stopping_rounds=25,
        eval_metric="mae",
        random_state=42,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    preds = np.clip(model.predict(X_test), 0, None)
    total_trees = int(model.best_iteration) + 1
    model.n_estimators = total_trees
    model.set_params(n_estimators=total_trees)

    metrics = {
        "version": 1,
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "mape": round(safe_mape(y_test.to_numpy(), preds), 2),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "total_trees": total_trees,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    shutil.copy2(MODEL_PATH, VERSIONS_DIR / "xgb_demand_v1.json")

    metadata = {
        "version": 1,
        "features": FEATURES,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "categories": categories,
        "metrics": metrics,
        "last_updated": dt.datetime.now().isoformat(timespec="seconds"),
    }
    META_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_subset = df.loc[X_train.index, FEATURES + [TARGET]]
    _update_replay_buffer(train_subset)

    _append_learning_log(
        {
            "timestamp": metadata["last_updated"],
            "event": "BASE_TRAINING",
            "version": 1,
            "new_rows": len(df),
            "test_mae": metrics["mae"],
            "r2": metrics["r2"],
            "total_trees": total_trees,
        }
    )

    return metrics


# ==============================================================================
# 2. SÜREKLİ ÖĞRENME (CONTINUAL / INCREMENTAL LEARNING)
# ==============================================================================
def incremental_learn(
    new_data: pd.DataFrame | list[dict[str, Any]],
    replay_sample_size: int = 1000,
    new_data_weight: float = NEW_DATA_SAMPLE_WEIGHT,
    n_new_trees: int = INCREMENTAL_TREES,
    learning_rate: float = INCREMENTAL_LR,
) -> dict[str, Any]:
    """
    Sahadan gelen yeni gözlemleri (gerçekleşen yolcu sayılarını) kullanarak
    mevcut modeli sıfırdan eğitmeden üzerine yeni karar ağaçları ekler.

    Adımlar:
    1. Ezberleme (overfit) itirazını önlemek için yeni veriyi %80 eğitim /
       %20 holdout doğrulama olarak ayırır (yeterli satır varsa).
    2. Mevcut modelin holdout üzerindeki hatasını (Pre-Update MAE) ölçer.
    3. Experience Replay tamponundan geçmiş örnekler çekerek yeni veriyle harmanlar
       ve batch boyutundan bağımsız normalize edilmiş `sample_weight` uygular.
    4. Güncelleme sonrası görmediği %20 holdout hatasını (Post-Update MAE) ve
       geçmiş hafıza korumasını (Retention MAE) raporlar.
    """
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Temel model bulunamadı. Önce 'python -m src.ai.train' ile v1 modelini eğitin."
        )

    new_df = (
        new_data.copy()
        if isinstance(new_data, pd.DataFrame)
        else pd.DataFrame(new_data)
    )
    if new_df.empty:
        raise ValueError("Sürekli öğrenme için en az 1 satır yeni veri gereklidir.")

    missing_cols = set(FEATURES + [TARGET]) - set(new_df.columns)
    if missing_cols:
        raise ValueError(f"Yeni veride eksik sütunlar var: {missing_cols}")

    metadata: dict[str, Any] = json.loads(META_PATH.read_text(encoding="utf-8"))
    categories: dict[str, list[Any]] = metadata["categories"]

    current_model = xgb.XGBRegressor()
    current_model.load_model(MODEL_PATH)

    # ADIM 1: %80 Eğitim / %20 Görmediği Holdout Ayrımı (Overfit Koruması)
    if len(new_df) >= 5:
        new_train_df, new_eval_df = train_test_split(
            new_df, test_size=0.20, random_state=42
        )
        eval_split = "holdout_20pct"
    else:
        new_train_df = new_df
        new_eval_df = new_df
        eval_split = "in_sample_small_batch"

    X_new_train = _encode_features(new_train_df, categories)
    y_new_train = pd.to_numeric(new_train_df[TARGET], errors="raise").astype(float)

    X_new_eval = _encode_features(new_eval_df, categories)
    y_new_eval = pd.to_numeric(new_eval_df[TARGET], errors="raise").astype(float)

    # ADIM 2: Öğrenme Öncesi Hata (Pre-Update MAE — Holdout Üzerinde)
    pre_preds = np.clip(current_model.predict(X_new_eval), 0, None)
    pre_mae = float(mean_absolute_error(y_new_eval, pre_preds))
    drift_detected = pre_mae >= DRIFT_MAE_THRESHOLD

    # ADIM 3: Experience Replay Tamponu & Batch Boyutundan Bağımsız Ağırlık
    if REPLAY_BUFFER_PATH.exists():
        replay_df = pd.read_csv(REPLAY_BUFFER_PATH)
    elif DEFAULT_CSV_PATH.exists():
        replay_df = pd.read_csv(DEFAULT_CSV_PATH).sample(
            n=min(REPLAY_BUFFER_MAX_ROWS, 5000), random_state=42
        )
        _update_replay_buffer(replay_df)
    else:
        replay_df = pd.DataFrame(columns=FEATURES + [TARGET])

    if not replay_df.empty:
        n_replay = min(len(replay_df), replay_sample_size)
        replay_sample = replay_df.sample(n=n_replay, random_state=42)
        X_replay = _encode_features(replay_sample, categories)
        y_replay = replay_sample[TARGET].astype(float)

        retention_eval_X = X_replay.iloc[: min(300, len(X_replay))]
        retention_eval_y = y_replay.iloc[: min(300, len(y_replay))]
        retention_before = float(
            mean_absolute_error(
                retention_eval_y,
                np.clip(current_model.predict(retention_eval_X), 0, None),
            )
        )

        # Batch boyutundan bağımsız gradyan payı normalizasyonu
        effective_weight = max(
            1.0,
            float(new_data_weight) * (len(X_replay) / max(1, len(X_new_train))) * 0.35,
        )

        X_train_inc = pd.concat([X_replay, X_new_train], ignore_index=True)
        y_train_inc = pd.concat([y_replay, y_new_train], ignore_index=True)
        weights = np.concatenate(
            [
                np.ones(len(X_replay), dtype=float),
                np.full(len(X_new_train), effective_weight, dtype=float),
            ]
        )
    else:
        effective_weight = float(new_data_weight)
        X_train_inc = X_new_train
        y_train_inc = y_new_train
        weights = np.full(len(X_new_train), effective_weight, dtype=float)
        retention_before = None

    # ADIM 4: Mevcut Ağaçların Üzerine Artımlı Eğitim (Incremental Boosting)
    updated_model = xgb.XGBRegressor(
        n_estimators=n_new_trees,
        max_depth=5,
        learning_rate=learning_rate,
        subsample=0.85,
        colsample_bytree=0.85,
        enable_categorical=True,
        eval_metric="mae",
        random_state=int(dt.datetime.now().timestamp()) % 100_000,
    )
    updated_model.fit(
        X_train_inc,
        y_train_inc,
        sample_weight=weights,
        xgb_model=str(MODEL_PATH),
        verbose=False,
    )

    # Tüm v1 + yeni eklenen ağaçların reload() sonrasında aktif kalmasını garantile
    total_trees = len(updated_model.get_booster().get_dump())
    updated_model.get_booster().set_attr(best_iteration=None)
    updated_model.n_estimators = total_trees
    updated_model.set_params(n_estimators=total_trees)

    # ADIM 5: Görmediği %20 Holdout Üzerinde Öğrenme Sonrası Performans & Unutma Kontrolü
    post_preds = np.clip(updated_model.predict(X_new_eval), 0, None)
    post_mae = float(mean_absolute_error(y_new_eval, post_preds))

    retention_after = None
    if not replay_df.empty:
        retention_after = float(
            mean_absolute_error(
                retention_eval_y,
                np.clip(updated_model.predict(retention_eval_X), 0, None),
            )
        )

    # ADIM 6: Yeni Versiyonu Kaydet ve Hafıza Tamponunu Tüm Yeni Veri İle Güncelle
    new_version = int(metadata.get("version", 1)) + 1

    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    updated_model.save_model(MODEL_PATH)
    shutil.copy2(MODEL_PATH, VERSIONS_DIR / f"xgb_demand_v{new_version}.json")

    _update_replay_buffer(new_df)

    now_str = dt.datetime.now().isoformat(timespec="seconds")
    metadata["version"] = new_version
    metadata["last_updated"] = now_str
    metadata["metrics"]["total_trees"] = total_trees
    metadata["metrics"]["last_incremental_pre_mae"] = round(pre_mae, 2)
    metadata["metrics"]["last_incremental_post_mae"] = round(post_mae, 2)
    META_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "version": new_version,
        "new_samples_learned": int(len(new_train_df)),
        "holdout_eval_samples": int(len(new_eval_df)),
        "eval_split": eval_split,
        "effective_sample_weight": round(effective_weight, 2),
        "drift_detected": drift_detected,
        "pre_update_mae": round(pre_mae, 2),
        "post_update_mae": round(post_mae, 2),
        "error_reduction_pct": round(
            ((pre_mae - post_mae) / pre_mae * 100) if pre_mae > 0 else 0.0, 1
        ),
        "retention_mae_before": round(retention_before, 2) if retention_before is not None else None,
        "retention_mae_after": round(retention_after, 2) if retention_after is not None else None,
        "total_trees": total_trees,
    }

    _append_learning_log(
        {
            "timestamp": now_str,
            "event": "INCREMENTAL_UPDATE",
            **report,
        }
    )

    return report


# ==============================================================================
# TERMİNALDEN DOĞRUDAN TEMEL EĞİTİM
# ==============================================================================
if __name__ == "__main__":
    sonuc = train_model(DEFAULT_CSV_PATH)
    print("Temel model (v1) eğitildi ve deneyim havuzu oluşturuldu:")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
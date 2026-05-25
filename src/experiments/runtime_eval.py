# -*- coding: utf-8 -*-
"""
05_runtime_eval.py
Evaluación "runtime" simulada a partir de ventanas (03), re-entrenando con train+eval y
aplicando lógica de suavizado k-de-m sobre el split de test.

Ejemplos:
  python NTHU_DDD/05_runtime_eval.py --csv NTHU_DDD/features/windows_win4_hop2.csv \
    --models svm,rf --feature-grid core --smooth-k 3 --smooth-m 5 --tag win4_hop2

  # Para incluir también single-features:
  python NTHU_DDD/05_runtime_eval.py --csv NTHU_DDD/features/windows_win4_hop2.csv \
    --models svm,rf --feature-grid full --smooth-k 3 --smooth-m 5 --tag win4_hop2
"""

import argparse
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd

# sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)

# Keras opcional (CNN)
_TF_OK = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    _TF_OK = False

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
RESULTS_DIR = resolve_path(PATHS["results"]["results_dir"])

# -----------------------
# helpers E/S acumulativa
# -----------------------
def save_or_append(df_new: pd.DataFrame, out_path: Path, key_cols):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        try:
            df_old = pd.read_csv(out_path)
            df_all = pd.concat([df_old, df_new], ignore_index=True)
            df_all = df_all.drop_duplicates(subset=key_cols, keep="last")
        except Exception:
            df_all = df_new.copy()
    else:
        df_all = df_new.copy()
    df_all.to_csv(out_path, index=False)
    print(f"[SAVE] {out_path}")

def infer_tag_from_csv(csv_path: Path) -> str:
    stem = csv_path.stem  # e.g. windows_win4_hop2
    if stem.startswith("windows_"):
        return stem[len("windows_"):]
    return stem

# -----------------------
# feature sets para runtime
# -----------------------

# Core sets "minimalistas" que usamos para trade-off por familias
CORE_SETS = {
    "eyes": ["perclos", "ear_mean"],
    "mouth": ["mar_mean"],
    "pose": ["yaw_range", "tilt_var"],
    "curvature": ["time_eyecurv_high_sec"],
}

# Lista explícita de todas las features que se quieren considerar como single-features
# (equivale a la unión de los core sets completos utilizados en el estudio offline).
ALL_SINGLE_FEATURES = sorted(set([
    "perclos", "blinks_per_min", "mcd_sec",
    "ear_mean", "ear_std", "eye_valid_ratio",
    "mar_mean", "mar_max", "time_mar_high_sec",
    "tilt_abs_mean", "tilt_var", "tilt_time_high_sec", "yaw_range",
    "eyecurv_mean", "eyecurv_max", "time_eyecurv_high_sec",
]))

def expand_feature_grid(mode: str):
    """
    mode == 'core' : solo core-sets y sus combinaciones.
    mode == 'full' : core-sets + combinaciones + single-features (cada una sola).
    """
    if mode == "core":
        combos = {
            "eyes": CORE_SETS["eyes"],
            "mouth": CORE_SETS["mouth"],
            "pose": CORE_SETS["pose"],
            "curvature": CORE_SETS["curvature"],
            "eyes+mouth": CORE_SETS["eyes"] + CORE_SETS["mouth"],
            "eyes+pose": CORE_SETS["eyes"] + CORE_SETS["pose"],
            "eyes+curvature": CORE_SETS["eyes"] + CORE_SETS["curvature"],
            "mouth+pose": CORE_SETS["mouth"] + CORE_SETS["pose"],
            "eyes+mouth+pose": CORE_SETS["eyes"] + CORE_SETS["mouth"] + CORE_SETS["pose"],
            "eyes+mouth+curvature": CORE_SETS["eyes"] + CORE_SETS["mouth"] + CORE_SETS["curvature"],
            "mouth+pose+curvature": CORE_SETS["mouth"] + CORE_SETS["pose"] + CORE_SETS["curvature"],
            "eyes+pose+curvature": CORE_SETS["eyes"] + CORE_SETS["pose"] + CORE_SETS["curvature"],
            "all_core": sum(CORE_SETS.values(), []),
        }
    else:  # "full" = core + single-features
        combos = expand_feature_grid("core")
        # Las single features se toman de ALL_SINGLE_FEATURES
        for s in ALL_SINGLE_FEATURES:
            combos[f"single::{s}"] = [s]
    return combos

# -----------------------
# carga y splits
# -----------------------
def load_windows(csv_path: Path, min_valid: float, min_frames: int):
    df = pd.read_csv(csv_path)
    # filtro de calidad
    df = df[(df["valid_ratio"] >= min_valid) & (df["n_frames"] >= min_frames)].copy()
    # target unificado (de 03): label_win si existe, si no lbl_drowsiness
    y = df["label_win"].astype(int) if "label_win" in df.columns else df["lbl_drowsiness"].astype(int)
    return df, y

def split_by_flag(df: pd.DataFrame):
    return (
        df[df["dataset_split"]=="train"].copy(),
        df[df["dataset_split"]=="eval"].copy(),
        df[df["dataset_split"]=="test"].copy(),
    )

# -----------------------
# Modelos (alineados con 04)
# -----------------------
def make_model(name: str, n_features: int):
    name = name.lower()
    if name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(probability=True, random_state=42, class_weight="balanced"))
        ])
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400, max_depth=None, n_jobs=-1, random_state=42
        )
    if name == "ann":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64),
                                  activation="relu",
                                  solver="adam",
                                  alpha=1e-4,
                                  batch_size=128,
                                  learning_rate_init=1e-3,
                                  max_iter=200,
                                  early_stopping=True,
                                  n_iter_no_change=10,
                                  random_state=42))
        ])
    if name == "cnn":
        if not _TF_OK:
            print("[WARN] TensorFlow/Keras no disponible: se omite 'cnn'.")
            return None
        def build():
            inp = keras.Input(shape=(n_features, 1))
            x = layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
            x = layers.Conv1D(32, 3, padding="same", activation="relu")(x)
            x = layers.GlobalAveragePooling1D()(x)
            x = layers.Dropout(0.25)(x)
            x = layers.Dense(64, activation="relu")(x)
            out = layers.Dense(1, activation="sigmoid")(x)
            model = keras.Model(inp, out)
            model.compile(optimizer=keras.optimizers.Adam(1e-3),
                          loss="binary_crossentropy",
                          metrics=["accuracy","AUC"])
            return model
        return build()
    raise ValueError(f"Modelo no soportado: {name}")

def class_weights_for(y):
    # balance simple para Keras
    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    if pos == 0 or neg == 0:
        return None
    w_pos = neg / (pos + 1e-9)
    return {0: 1.0, 1: w_pos}

def fit_proba(model_name, model, X_tr, y_tr, X_ev=None):
    name = model_name.lower()
    if name in ("svm","rf","ann"):
        # Ajustes básicos (sin grid para rapidez)
        if name == "svm" and isinstance(model, Pipeline):
            model.set_params(**{"svc__C": 1.0, "svc__gamma": "scale", "svc__kernel": "rbf"})
        model.fit(X_tr, y_tr)
        def _proba(X):
            return model.predict_proba(X)[:,1]
        return model, _proba

    if name == "cnn":
        if model is None:
            return None, None
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_tr_s = X_tr_s.reshape((-1, X_tr_s.shape[1], 1))
        cw = class_weights_for(y_tr)
        es = keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=8, restore_best_weights=True
        )
        if X_ev is not None:
            X_ev_s = scaler.transform(X_ev[0]).reshape((-1, X_tr.shape[1], 1))
            y_ev   = X_ev[1]
            val = (X_ev_s, y_ev)
        else:
            val = None
        model.fit(
            X_tr_s, y_tr,
            epochs=50, batch_size=128, verbose=0,
            validation_data=val, class_weight=cw, callbacks=[es]
        )
        def _proba(X):
            Xs = scaler.transform(X).reshape((-1, X.shape[1], 1))
            return model.predict(Xs, verbose=0).ravel()
        return model, _proba

    raise ValueError("Modelo desconocido")

# -----------------------
# Runtime smoothing y métricas
# -----------------------
def k_of_m_smoother(scores, k=3, m=5, thr=0.5):
    """
    Devuelve etiquetas 0/1: 1 si en la ventana deslizante de tamaño m hay >=k scores >= thr.
    """
    if m <= 1:
        return (scores >= thr).astype(int)
    out = np.zeros_like(scores, dtype=int)
    from collections import deque
    dq = deque()
    count = 0
    for i, s in enumerate(scores):
        dq.append(s)
        if s >= thr:
            count += 1
        if len(dq) > m:
            v = dq.popleft()
            if v >= thr:
                count -= 1
        if len(dq) == m and count >= k:
            out[i] = 1
        else:
            out[i] = 0
    return out

def compute_basic_metrics(y_true, y_pred, y_proba):
    met = {
        "acc": accuracy_score(y_true, y_pred) if len(y_true) else np.nan,
        "f1":  f1_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "prec": precision_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "rec": recall_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "auc": np.nan
    }
    try:
        if (y_proba is not None) and len(np.unique(y_true)) == 2:
            met["auc"] = roc_auc_score(y_true, y_proba)
    except Exception:
        met["auc"] = np.nan
    return met

def detection_latency_seconds(df_clip, y_pred_smooth):
    """
    Latencia desde el primer 1 real hasta el primer 1 predicho tras esa transición.
    Usa end_sec de cada ventana como "timestamp".
    Devuelve latencia en segundos (np.nan si no hay positivos reales o predichos).
    """
    if "end_sec" not in df_clip.columns:
        return np.nan
    y_true = df_clip["label_win"].astype(int).values if "label_win" in df_clip.columns else df_clip["lbl_drowsiness"].astype(int).values
    t_sec = df_clip["end_sec"].values
    # primer índice donde y_true pasa de 0->1
    idx_true = None
    prev = 0
    for i, v in enumerate(y_true):
        if prev == 0 and v == 1:
            idx_true = i
            break
        prev = v
    if idx_true is None:
        return np.nan
    # primer índice i>=idx_true con y_pred_smooth[i]==1
    idx_pred = None
    for i in range(idx_true, len(y_pred_smooth)):
        if y_pred_smooth[i] == 1:
            idx_pred = i
            break
    if idx_pred is None:
        return np.nan
    return float(t_sec[idx_pred] - t_sec[idx_true])

# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Ruta a windows_*.csv de 03")
    ap.add_argument("--models", default="svm,rf", help="Modelos separados por coma (svm,rf,ann,cnn)")
    ap.add_argument("--feature-grid", choices=["core","full"], default="core")
    ap.add_argument("--feature-set", default="", help="Opcional: usar solo un set (coincide con clave del grid)")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--thr", type=float, default=0.5, help="Umbral de prob para positivo")
    ap.add_argument("--smooth-k", type=int, default=3)
    ap.add_argument("--smooth-m", type=int, default=5)
    ap.add_argument("--tag", type=str, default="", help="Etiqueta de resultados (si se omite, se infiere del nombre del CSV)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    tag = args.tag.strip() or infer_tag_from_csv(csv_path)

    df_all, _ = load_windows(csv_path, args.min_valid, args.min_frames)
    dtr, dev, dte = split_by_flag(df_all)
    print(f"[INFO] Ventanas -> train: {len(dtr)} | eval: {len(dev)} | test: {len(dte)}")

    features_grid = expand_feature_grid(args.feature_grid)
    if args.feature_set:
        if args.feature_set not in features_grid:
            raise SystemExit(f"[ERR] feature_set '{args.feature_set}' no existe en grid '{args.feature_grid}'")
        features_grid = {args.feature_set: features_grid[args.feature_set]}

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    rows_pred_all = []   # predicciones por ventana (test)
    rows_summary  = []   # métricas/latencia por (model, feature_set) y por escenario

    for model_name in models:
        print(f"[RUN] modelo={model_name}")
        for set_name, cols in features_grid.items():
            # ===== Preparar datos =====
            X_tr = pd.concat([dtr[cols], dev[cols]], axis=0).values  # re-entreno con train+eval
            y_tr = pd.concat([
                (dtr["label_win"] if "label_win" in dtr.columns else dtr["lbl_drowsiness"]).astype(int),
                (dev["label_win"] if "label_win" in dev.columns else dev["lbl_drowsiness"]).astype(int)
            ], axis=0).values
            X_te = dte[cols].values
            y_te = (dte["label_win"] if "label_win" in dte.columns else dte["lbl_drowsiness"]).astype(int).values

            model = make_model(model_name, n_features=len(cols))
            if model_name == "cnn":
                # usar eval como validación si existe
                X_ev = (dev[cols].values,
                        (dev["label_win"] if "label_win" in dev.columns else dev["lbl_drowsiness"]).astype(int).values
                        ) if len(dev) else None
                fitted, prob_fn = fit_proba(model_name, model, X_tr, y_tr, X_ev)
            else:
                fitted, prob_fn = fit_proba(model_name, model, X_tr, y_tr, None)

            if fitted is None or prob_fn is None:
                print(f"[WARN] {model_name} no disponible; se omite.")
                continue

            # ===== Predicciones por clip para simular tiempo y suavizar =====
            # Orden estable por (subject, scenario, video, win_id)
            dte_ordered = dte.sort_values(["subject","scenario","video","win_id"]).copy()
            scores_all = prob_fn(dte_ordered[cols].values)
            # Adjunta scores al DF ordenado
            dte_ordered["_score"] = scores_all

            # Suavizado k-de-m y métricas por clip y por escenario
            latencies = []

            # guardar predicciones por ventana
            for (subj, scn, vid), df_clip in dte_ordered.groupby(["subject","scenario","video"], sort=False):
                scores = df_clip["_score"].values
                y_true_clip = (df_clip["label_win"] if "label_win" in df_clip.columns else df_clip["lbl_drowsiness"]).astype(int).values
                y_pred_smooth_clip = k_of_m_smoother(scores, k=args.smooth_k, m=args.smooth_m, thr=args.thr)

                for i, (idx, row) in enumerate(df_clip.iterrows()):
                    rows_pred_all.append({
                        "tag": tag, "model": model_name, "feature_set": set_name,
                        "subject": subj, "scenario": scn, "video": vid,
                        "win_id": int(row["win_id"]),
                        "start_sec": float(row["start_sec"]), "end_sec": float(row["end_sec"]),
                        "y_true": int(y_true_clip[i]),
                        "score": float(scores[i]),
                        "y_pred_smooth": int(y_pred_smooth_clip[i])
                    })

                # latencia de detección (si hay transición a 1)
                lat = detection_latency_seconds(df_clip, y_pred_smooth_clip)
                if not np.isnan(lat):
                    latencies.append(lat)

            # Métricas globales test (con suavizado)
            y_true_all = (dte_ordered["label_win"] if "label_win" in dte_ordered.columns else dte_ordered["lbl_drowsiness"]).astype(int).values
            y_pred_all = k_of_m_smoother(dte_ordered["_score"].values, k=args.smooth_k, m=args.smooth_m, thr=args.thr)

            met_overall = compute_basic_metrics(y_true_all, y_pred_all, dte_ordered["_score"].values)
            rows_summary.append({
                "tag": tag, "model": model_name, "feature_set": set_name, "scenario": "ALL",
                "acc": met_overall["acc"], "f1": met_overall["f1"], "prec": met_overall["prec"],
                "rec": met_overall["rec"], "auc": met_overall["auc"],
                "latency_sec_mean": (np.mean(latencies) if len(latencies) else np.nan),
                "latency_sec_median": (np.median(latencies) if len(latencies) else np.nan),
                "smooth_k": args.smooth_k, "smooth_m": args.smooth_m, "thr": args.thr
            })

            # por escenario
            for scn, df_s in dte_ordered.groupby("scenario"):
                y_true_s = (df_s["label_win"] if "label_win" in df_s.columns else df_s["lbl_drowsiness"]).astype(int).values
                y_pred_s = k_of_m_smoother(df_s["_score"].values, k=args.smooth_k, m=args.smooth_m, thr=args.thr)
                met_s = compute_basic_metrics(y_true_s, y_pred_s, df_s["_score"].values)

                # latencia por escenario
                lat_s = []
                for (_, _, _), df_clip in df_s.groupby(["subject","scenario","video"], sort=False):
                    scores = df_clip["_score"].values
                    yp = k_of_m_smoother(scores, k=args.smooth_k, m=args.smooth_m, thr=args.thr)
                    lat = detection_latency_seconds(df_clip, yp)
                    if not np.isnan(lat):
                        lat_s.append(lat)

                rows_summary.append({
                    "tag": tag, "model": model_name, "feature_set": set_name, "scenario": scn,
                    "acc": met_s["acc"], "f1": met_s["f1"], "prec": met_s["prec"],
                    "rec": met_s["rec"], "auc": met_s["auc"],
                    "latency_sec_mean": (np.mean(lat_s) if len(lat_s) else np.nan),
                    "latency_sec_median": (np.median(lat_s) if len(lat_s) else np.nan),
                    "smooth_k": args.smooth_k, "smooth_m": args.smooth_m, "thr": args.thr
                })

            # Guardar predicciones por ventana para este (modelo, set)
            df_preds = pd.DataFrame([r for r in rows_pred_all
                                     if r["tag"]==tag and r["model"]==model_name and r["feature_set"]==set_name])
            if not df_preds.empty:
                # IMPORTANTE: sanear nombre para el sistema de archivos (Windows no permite ':')
                safe_set_name = re.sub(r"[^A-Za-z0-9_+\.-]+", "_", set_name)
                out_pred = RESULTS_DIR / f"runtime_predictions_{tag}_{model_name}_{safe_set_name}.csv"
                save_or_append(
                    df_preds,
                    out_pred,
                    key_cols=["tag","model","feature_set","subject","scenario","video","win_id"]
                )

    # Guardar resumen (acumulativo por tag)
    df_summary = pd.DataFrame(rows_summary)
    if not df_summary.empty:
        out_sum = RESULTS_DIR / f"runtime_summary_{tag}.csv"
        save_or_append(df_summary, out_sum,
                       key_cols=["tag","model","feature_set","scenario","smooth_k","smooth_m","thr"])

if __name__ == "__main__":
    main()
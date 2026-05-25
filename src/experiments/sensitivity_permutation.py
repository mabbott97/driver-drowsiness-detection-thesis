# NTHU_DDD/06_sensitivity.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import json
from time import time

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
)

# Opcional: TensorFlow/Keras para CNN
_TF_OK = True
try:
    import tensorflow as tf  # noqa
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    _TF_OK = False

ROOT = Path("NTHU_DDD").resolve()
RESULTS_DIR = resolve_path(PATHS["results"]["results_dir"])

# -----------------------
# util guardado acumulativo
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
    stem = csv_path.stem  # e.g., windows_win4_hop2
    if stem.startswith("windows_"):
        return stem[len("windows_"):]
    return stem

# -----------------------
# selección de features
# -----------------------

# NUEVO: core sets "minimalistas" para ojos, boca, pose y curvatura
CORE_SETS = {
    "eyes": ["perclos", "ear_mean"],
    "mouth": ["mar_mean"],
    "pose": ["yaw_range", "tilt_var"],
    "curvature": ["time_eyecurv_high_sec"],
}

# NUEVO: lista explícita de TODAS las features a considerar como single features
# (equivale a la unión de los core sets originales "completos" del estudio)
ALL_SINGLE_FEATURES = sorted(set([
    "perclos", "blinks_per_min", "mcd_sec", "ear_mean", "ear_std", "eye_valid_ratio",
    "mar_mean", "mar_max", "time_mar_high_sec",
    "tilt_abs_mean", "tilt_var", "tilt_time_high_sec", "yaw_range",
    "eyecurv_mean", "eyecurv_max", "time_eyecurv_high_sec",
]))

def expand_feature_grid(mode: str):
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
        # CAMBIO: las single features se toman de ALL_SINGLE_FEATURES,
        # no de la unión de CORE_SETS (que ahora es minimalista).
        singles = ALL_SINGLE_FEATURES
        for s in singles:
            combos[f"single::{s}"] = [s]
    return combos

# -----------------------
# carga y split
# -----------------------
def load_windows(csv_path: Path, min_valid: float, min_frames: int):
    df = pd.read_csv(csv_path)
    df = df[(df["valid_ratio"] >= min_valid) & (df["n_frames"] >= min_frames)].copy()
    y = df["label_win"].astype(int) if "label_win" in df.columns else df["lbl_drowsiness"].astype(int)
    return df, y

def split_by_flag(df: pd.DataFrame):
    dtr = df[df["dataset_split"]=="train"].copy()
    dev = df[df["dataset_split"]=="eval"].copy()
    dte = df[df["dataset_split"]=="test"].copy()
    return dtr, dev, dte

# -----------------------
# modelos (alineados con 04)
# -----------------------
def make_model(name: str, n_features: int):
    name = name.lower()
    if name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(probability=True, random_state=42, C=1.0, kernel="rbf", gamma="scale"))
        ])
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2,
            random_state=42, n_jobs=-1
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
    # balance simple: inverso de frecuencia
    y = np.asarray(y).astype(int)
    p1 = max(np.mean(y==1), 1e-6)
    w1 = 0.5 / p1
    w0 = 0.5 / (1.0 - p1 + 1e-6)
    return {0: w0, 1: w1}

def fit_model(model_name, model, X_tr, y_tr, X_ev, y_ev):
    model_name = model_name.lower()
    if model_name in ("svm","rf","ann"):
        # balance para SVM
        if model_name == "svm":
            if isinstance(model, Pipeline):
                svc = model.get_params()["svc"]
                svc.set_params(class_weight="balanced")
        # ANN no usa sample_weight (sklearn < 1.4), lo dejamos por defecto
        model.fit(X_tr, y_tr)
        # funciones de predicción para importancia
        def predict_proba_fn(X):
            return model.predict_proba(X)[:,1]
        def predict_label_fn(X):
            return model.predict(X)
        # envoltorio para transformación (para CNN no aplica)
        transform_fn = lambda X: X
        return model, predict_proba_fn, predict_label_fn, transform_fn

    if model_name == "cnn":
        if model is None:
            return None, None, None, None
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_ev_s = scaler.transform(X_ev) if X_ev is not None else None

        X_tr_s = X_tr_s.reshape((-1, X_tr_s.shape[1], 1))
        X_ev_s = X_ev_s.reshape((-1, X_ev_s.shape[1], 1)) if X_ev_s is not None else None

        cw = class_weights_for(y_tr)
        es = keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=8, restore_best_weights=True
        )
        model.fit(
            X_tr_s, y_tr,
            validation_data=(X_ev_s, y_ev) if X_ev_s is not None else None,
            epochs=50, batch_size=128, verbose=0,
            callbacks=[es],
            class_weight=cw
        )
        def predict_proba_fn(X):
            Xs = scaler.transform(X).reshape((-1, X.shape[1], 1))
            return model.predict(Xs, verbose=0).ravel()
        def predict_label_fn(X):
            p = predict_proba_fn(X)
            return (p >= 0.5).astype(int)
        transform_fn = lambda X: X  # ya aplicamos scaler interno arriba
        return model, predict_proba_fn, predict_label_fn, transform_fn

    raise ValueError(f"Modelo desconocido: {model_name}")

# -----------------------
# métricas + importancia por permutación genérica
# -----------------------
def pick_metric(y_true, proba, pred):
    # Usamos AUC si tenemos proba y ambas clases
    if proba is not None and len(np.unique(y_true)) == 2:
        try:
            val = roc_auc_score(y_true, proba)
            return val, "auc"
        except Exception:
            pass
    # fallback: F1
    return f1_score(y_true, pred, zero_division=0), "f1"

def permutation_importance_generic(predict_proba_fn, predict_label_fn, X, y, n_repeats=5, random_state=42):
    rng = np.random.default_rng(random_state)
    # baseline
    proba = None
    try:
        proba = predict_proba_fn(X)
    except Exception:
        proba = None
    pred = predict_label_fn(X)
    base, metric_name = pick_metric(y, proba, pred)

    F = X.shape[1]
    importances = np.zeros((n_repeats, F), dtype=float)
    for j in range(F):
        for r in range(n_repeats):
            Xp = X.copy()
            perm_idx = rng.permutation(X.shape[0])
            Xp[:, j] = Xp[perm_idx, j]
            p_prob = None
            try:
                p_prob = predict_proba_fn(Xp)
            except Exception:
                p_prob = None
            p_pred = predict_label_fn(Xp)
            val_r, _ = pick_metric(y, p_prob, p_pred)
            importances[r, j] = base - val_r  # caída del score
    imp_mean = importances.mean(axis=0)
    imp_std  = importances.std(axis=0)
    return imp_mean, imp_std, base, metric_name

# -----------------------
# SHAP para RF (opcional)
# -----------------------
def shap_importance_rf(rf_model, X, feature_names):
    try:
        import shap
    except Exception:
        print("[WARN] SHAP no disponible; se omite shap para RF.")
        return None
    try:
        expl = shap.TreeExplainer(rf_model)
        sv = expl.shap_values(X)  # para binario -> lista [neg, pos] o array
        # Tomamos la clase positiva si es lista
        if isinstance(sv, list):
            sv = sv[1]
        # importancia media absoluta por feature
        imp = np.mean(np.abs(sv), axis=0)
        return pd.DataFrame({
            "feature": feature_names,
            "importance_mean": imp,
            "method": ["shap"]*len(feature_names)
        })
    except Exception as e:
        print(f"[WARN] SHAP falló: {e}")
        return None

# -----------------------
# principal
# -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Ruta a windows_*.csv generado por 03")
    ap.add_argument("--models", default="rf", help="Modelos separados por coma (svm,rf,ann,cnn)")
    ap.add_argument("--feature-grid", choices=["core","full"], default="core")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--tag", type=str, default="", help="Etiqueta para nombrar resultados (si se omite, se infiere del nombre del CSV)")
    ap.add_argument("--method", choices=["perm","shap","both"], default="perm", help="Método de sensibilidad")
    ap.add_argument("--n-repeats", type=int, default=5, help="Repeticiones para permutación")
    ap.add_argument("--by-scenario", action="store_true", help="Calcular también importancia por escenario (perm)")
    ap.add_argument("--sample-eval", type=int, default=0, help="Submuestreo de eval para acelerar (0 = sin submuestreo)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    tag = args.tag.strip() or infer_tag_from_csv(csv_path)
    df_all, y_all = load_windows(csv_path, args.min_valid, args.min_frames)
    dtr, dev, dte = split_by_flag(df_all)
    print(f"[INFO] Ventanas -> train: {len(dtr)} | eval: {len(dev)} | test: {len(dte)}")

    if args.sample_eval and len(dev) > args.sample_eval:
        dev = dev.sample(n=args.sample_eval, random_state=42).reset_index(drop=True)
        print(f"[INFO] Eval submuestreado a {len(dev)} filas para acelerar.")

    features_grid = expand_feature_grid(args.feature_grid)
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    rows_perm_all = []
    rows_perm_scn = []
    rows_shap = []

    for model_name in models:
        print(f"[RUN] modelo={model_name}")
        for set_name, cols in features_grid.items():
            # X, y
            Xtr = dtr[cols].values
            ytr = (dtr["label_win"].astype(int).values
                   if "label_win" in dtr.columns else dtr["lbl_drowsiness"].astype(int).values)
            Xev = dev[cols].values
            yev = (dev["label_win"].astype(int).values
                   if "label_win" in dev.columns else dev["lbl_drowsiness"].astype(int).values)

            model = make_model(model_name, n_features=len(cols))
            if model is None:
                continue
            model, proba_fn, pred_fn, _ = fit_model(model_name, model, Xtr, ytr, Xev, yev)

            # --- Permutation importance (ALL)
            if args.method in ("perm", "both"):
                imp_mean, imp_std, base, mname = permutation_importance_generic(
                    proba_fn, pred_fn, Xev, yev, n_repeats=args.n_repeats, random_state=42
                )
                for f, mu, sd in zip(cols, imp_mean, imp_std):
                    rows_perm_all.append({
                        "tag": tag, "model": model_name, "feature_set": set_name,
                        "scenario": "ALL", "feature": f, "method": "perm",
                        "importance_mean": float(mu), "importance_std": float(sd),
                        "base_metric": float(base), "metric_name": mname,
                        "n_eval": int(len(yev))
                    })

                # por escenario (perm)
                if args.by_scenario:
                    for scn, df_s in dev.groupby("scenario"):
                        Xs = df_s[cols].values
                        ys = (df_s["label_win"].astype(int).values
                              if "label_win" in df_s.columns else df_s["lbl_drowsiness"].astype(int).values)
                        if len(ys) < 5:  # muy pocos, omite
                            continue
                        mu, sd, base_s, mname_s = permutation_importance_generic(
                            proba_fn, pred_fn, Xs, ys, n_repeats=args.n_repeats, random_state=42
                        )
                        for f, m_, s_ in zip(cols, mu, sd):
                            rows_perm_scn.append({
                                "tag": tag, "model": model_name, "feature_set": set_name,
                                "scenario": scn, "feature": f, "method": "perm",
                                "importance_mean": float(m_), "importance_std": float(s_),
                                "base_metric": float(base_s), "metric_name": mname_s,
                                "n_eval": int(len(ys))
                            })

            # --- SHAP para RF (solo ALL)
            if args.method in ("shap", "both") and model_name == "rf":
                # Si el modelo está en Pipeline (no lo está; es RF plano) ajusta en consecuencia
                rf = model
                try:
                    from sklearn.pipeline import Pipeline as _P
                    if isinstance(model, _P):
                        rf = model.named_steps.get("rf", None)
                except Exception:
                    pass
                if hasattr(rf, "feature_importances_"):
                    shap_df = shap_importance_rf(rf, Xev, cols)
                    if shap_df is not None:
                        shap_df["tag"] = tag
                        shap_df["model"] = model_name
                        shap_df["feature_set"] = set_name
                        shap_df["scenario"] = "ALL"
                        rows_shap.extend(shap_df.to_dict("records"))

    # --- Guardado
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if rows_perm_all:
        df_perm_all = pd.DataFrame(rows_perm_all)
        save_or_append(df_perm_all, RESULTS_DIR / f"sensitivity_perm_{tag}.csv",
                       key_cols=["tag","model","feature_set","scenario","feature","method"])
    if rows_perm_scn:
        df_perm_scn = pd.DataFrame(rows_perm_scn)
        save_or_append(df_perm_scn, RESULTS_DIR / f"sensitivity_perm_by_scenario_{tag}.csv",
                       key_cols=["tag","model","feature_set","scenario","feature","method"])
    if rows_shap:
        df_shap = pd.DataFrame(rows_shap)
        save_or_append(df_shap, RESULTS_DIR / f"sensitivity_shap_rf_{tag}.csv",
                       key_cols=["tag","model","feature_set","scenario","feature","method"])

    print("[DONE] Sensitivity finished.")

if __name__ == "__main__":
    main()
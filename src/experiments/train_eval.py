# NTHU_DDD/04_train_eval.py
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

# ---- Keras opcional para la CNN ----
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
    stem = Path(csv_path).stem  # e.g., windows_win4_hop2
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
    # Target: usar label_win si existe (03), si no lbl_drowsiness
    y = df["label_win"].astype(int) if "label_win" in df.columns else df["lbl_drowsiness"].astype(int)
    return df, y

def split_by_flag(df: pd.DataFrame):
    dtr = df[df["dataset_split"] == "train"].copy()
    dev = df[df["dataset_split"] == "eval"].copy()
    dte = df[df["dataset_split"] == "test"].copy()
    return dtr, dev, dte

# -----------------------
# util métricas
# -----------------------
def metrics_from(y_true, y_pred, y_proba=None):
    if y_true is None or y_pred is None or len(y_true) == 0:
        return {"acc": np.nan, "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan}
    out = {
        "acc":  accuracy_score(y_true, y_pred),
        "f1":   f1_score(y_true, y_pred, zero_division=0),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec":  recall_score(y_true, y_pred, zero_division=0),
        "auc":  np.nan
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        try:
            out["auc"] = roc_auc_score(y_true, y_proba)
        except Exception:
            out["auc"] = np.nan
    return out

def class_weights_for(y: np.ndarray):
    # pesos inversos para balance
    classes, counts = np.unique(y, return_counts=True)
    total = counts.sum()
    cw = {int(c): float(total / (len(classes) * cnt)) for c, cnt in zip(classes, counts)}
    return cw

# -----------------------
# Wrapper CNN estilo sklearn
# -----------------------
class Keras1DClassifier:
    def __init__(self, n_features: int, seed: int = 42):
        if not _TF_OK:
            raise RuntimeError("TensorFlow/Keras no disponible.")
        self.n_features = int(n_features)
        self.seed = int(seed)
        self.model = None
        self.scaler = StandardScaler()

    def _build(self):
        tf_random = tf.random.set_seed(self.seed)
        inp = keras.Input(shape=(self.n_features, 1))
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.25)(x)
        x = layers.Dense(64, activation="relu")(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy", keras.metrics.AUC(name="auc")])
        return model

    def fit(self, X, y, X_val=None, y_val=None, class_weight=None, epochs=60, batch_size=128, verbose=0):
        Xs = self.scaler.fit_transform(X)
        Xs = Xs.reshape((-1, Xs.shape[1], 1))
        Xv = None
        if X_val is not None:
            Xv = self.scaler.transform(X_val).reshape((-1, X_val.shape[1], 1))
        self.model = self._build()
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=10, restore_best_weights=True)
        ]
        self.model.fit(
            Xs, y,
            validation_data=(Xv, y_val) if Xv is not None else None,
            epochs=epochs, batch_size=batch_size, verbose=verbose,
            class_weight=class_weight,
            callbacks=callbacks
        )
        return self

    def predict_proba(self, X):
        Xs = self.scaler.transform(X).reshape((-1, X.shape[1], 1))
        proba = self.model.predict(Xs, verbose=0).ravel()
        # retornar matriz Nx2 tipo sklearn: P(0), P(1)
        proba_1 = proba
        proba_0 = 1.0 - proba_1
        return np.vstack([proba_0, proba_1]).T

    def predict(self, X):
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= 0.5).astype(int)

# -----------------------
# modelos
# -----------------------
def make_model(name: str, n_features: int):
    name = name.lower()
    if name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(probability=True, random_state=42))
        ])
    if name == "rf":
        return Pipeline([
            ("rf", RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_split=2,
                random_state=42, n_jobs=-1
            ))
        ])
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
        return Keras1DClassifier(n_features=n_features, seed=42)
    raise ValueError(f"Modelo no soportado: {name}")

def fit_and_eval(model_name, model, X_tr, y_tr, X_ev, y_ev):
    model_name = model_name.lower()

    # configurar hiperparámetros por defecto
    if model_name == "svm":
        model.set_params(**{"svc__C": 1.0, "svc__gamma": "scale", "svc__kernel": "rbf"})
    # rf y ann quedan por defecto

    # ajuste
    if model_name in ("svm", "rf", "ann"):
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_ev)[:, 1] if hasattr(model, "predict_proba") else None
        preds = model.predict(X_ev)
        return preds, probs

    if model_name == "cnn":
        if model is None:
            return None, None
        cw = class_weights_for(y_tr)
        model.fit(X_tr, y_tr, X_val=X_ev, y_val=y_ev, class_weight=cw, epochs=60, batch_size=128, verbose=0)
        probs = model.predict_proba(X_ev)[:, 1]
        preds = (probs >= 0.5).astype(int)
        return preds, probs

    raise ValueError("Modelo desconocido")

# -----------------------
# principal
# -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Ruta a windows_*.csv generado por 03")
    ap.add_argument("--models", default="svm,rf", help="Modelos separados por coma (svm,rf,ann,cnn)")
    ap.add_argument("--feature-grid", choices=["core","full"], default="core")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="", help="Etiqueta para nombrar resultados (si se omite, se infiere del nombre del CSV)")
    args = ap.parse_args()

    np.random.seed(args.seed)

    csv_path = Path(args.csv)
    tag = args.tag.strip() or infer_tag_from_csv(csv_path)

    df_all, y_all = load_windows(csv_path, args.min_valid, args.min_frames)
    dtr, dev, dte = split_by_flag(df_all)
    print(f"[INFO] Ventanas -> train: {len(dtr)} | eval: {len(dev)} | test: {len(dte)}")

    features_grid = expand_feature_grid(args.feature_grid)
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    rows_overall = []
    rows_by_scn  = []
    rows_single_overall = []
    rows_single_by_scn  = []
    rows_rank_rf = []

    for model_name in models:
        print(f"[RUN] modelo={model_name}")
        for set_name, cols in features_grid.items():
            Xtr = dtr[cols].values
            ytr = (dtr["label_win"].astype(int).values
                   if "label_win" in dtr.columns else dtr["lbl_drowsiness"].astype(int).values)
            Xev = dev[cols].values
            yev = (dev["label_win"].astype (int).values \
                   if "label_win" in dev.columns else dev["lbl_drowsiness"].astype(int).values)

            model = make_model(model_name, n_features=Xtr.shape[1])
            if model is None:
                continue

            preds_ev, probs_ev = fit_and_eval(model_name, model, Xtr, ytr, Xev, yev)
            m_ev = metrics_from(yev, preds_ev, probs_ev)

            # overall (eval)
            rows_overall.append({
                "tag": tag, "model": model_name, "feature_set": set_name, **m_ev
            })

            # por escenario (eval)
            for scn, df_s in dev.groupby("scenario"):
                Xs = df_s[cols].values
                ys = (df_s["label_win"].astype(int).values
                      if "label_win" in df_s.columns else df_s["lbl_drowsiness"].astype(int).values)

                if len(np.unique(ys)) < 2:
                    m_s = {"acc": np.nan, "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan}
                else:
                    # reusar modelo entrenado para evaluación por escenario
                    if model_name in ("svm", "rf", "ann"):
                        ps = model.predict(Xs)
                        pr = model.predict_proba(Xs)[:, 1] if hasattr(model, "predict_proba") else None
                    else:  # cnn
                        ps = model.predict(Xs)
                        pr = model.predict_proba(Xs)[:, 1]
                    m_s = metrics_from(ys, ps, pr)

                rows_by_scn.append({
                    "tag": tag, "model": model_name, "feature_set": set_name, "scenario": scn, **m_s
                })

            # ranking RF (solo sets no "single::")
            if model_name == "rf" and not set_name.startswith("single::"):
                rf_step = None
                if isinstance(model, Pipeline):
                    rf_step = model.named_steps.get("rf", None)
                if rf_step is not None and hasattr(rf_step, "feature_importances_"):
                    importances = rf_step.feature_importances_
                    for feat, imp in sorted(zip(cols, importances), key=lambda t: t[1], reverse=True):
                        rows_rank_rf.append({
                            "tag": tag, "feature_set": set_name, "feature": feat, "importance": float(imp)
                        })

            # single-features resumen
            if set_name.startswith("single::"):
                feat = set_name.split("single::", 1)[1]
                rows_single_overall.append({
                    "tag": tag, "model": model_name, "feature": feat, **m_ev
                })
                for scn, df_s in dev.groupby("scenario"):
                    Xs = df_s[cols].values
                    ys = (df_s["label_win"].astype(int).values
                          if "label_win" in df_s.columns else df_s["lbl_drowsiness"].astype(int).values)
                    if len(np.unique(ys)) < 2:
                        m_s = {"acc": np.nan, "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan}
                    else:
                        if model_name in ("svm", "rf", "ann"):
                            ps = model.predict(Xs)
                            pr = model.predict_proba(Xs)[:, 1] if hasattr(model, "predict_proba") else None
                        else:  # cnn
                            ps = model.predict(Xs)
                            pr = model.predict_proba(Xs)[:, 1]
                        m_s = metrics_from(ys, ps, pr)
                    rows_single_by_scn.append({
                        "tag": tag, "model": model_name, "feature": feat, "scenario": scn, **m_s
                    })

    # ---- a DataFrames
    df_overall = pd.DataFrame(rows_overall)
    df_by_scn  = pd.DataFrame(rows_by_scn)
    df_single_overall = pd.DataFrame(rows_single_overall)
    df_single_by_scn  = pd.DataFrame(rows_single_by_scn)
    df_rank_rf = pd.DataFrame(rows_rank_rf)

    # ---- guardar (acumulativo por tag)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_or_append(df_overall, RESULTS_DIR / f"metrics_overall_{tag}.csv",
                   key_cols=["tag","model","feature_set"])
    save_or_append(df_by_scn, RESULTS_DIR / f"metrics_by_scenario_{tag}.csv",
                   key_cols=["tag","model","feature_set","scenario"])
    save_or_append(df_single_overall, RESULTS_DIR / f"metrics_by_single_feature_overall_{tag}.csv",
                   key_cols=["tag","model","feature"])
    save_or_append(df_single_by_scn, RESULTS_DIR / f"metrics_by_single_feature_scenario_{tag}.csv",
                   key_cols=["tag","model","feature","scenario"])
    if not df_rank_rf.empty:
        save_or_append(df_rank_rf, RESULTS_DIR / f"ranking_top_features_by_set_{tag}.csv",
                       key_cols=["tag","feature_set","feature"])

if __name__ == "__main__":
    main()

# NTHU_DDD/06b_sensitivity_fxe.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, f1_score

# Opcional: TensorFlow/Keras para CNN
_TF_OK = True
try:
    import tensorflow as tf  # noqa
    from tensorflow import keras
    from tensorflow.keras import layers
except Exception:
    _TF_OK = False

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
RESULTS_DIR = resolve_path(PATHS["results"]["results_dir"])

# -------------------------------------------------------
# util guardado acumulativo (igual que en 06_sensitivity)
# -------------------------------------------------------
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

# -------------------------------------------------------
# carga y split (igual que 06)
# -------------------------------------------------------
def load_windows(csv_path: Path, min_valid: float, min_frames: int):
    df = pd.read_csv(csv_path)
    df = df[(df["valid_ratio"] >= min_valid) & (df["n_frames"] >= min_frames)].copy()
    y = df["label_win"].astype(int) if "label_win" in df.columns else df["lbl_drowsiness"].astype(int)
    return df, y


def split_by_flag(df: pd.DataFrame):
    dtr = df[df["dataset_split"] == "train"].copy()
    dev = df[df["dataset_split"] == "eval"].copy()
    dte = df[df["dataset_split"] == "test"].copy()
    return dtr, dev, dte

# -------------------------------------------------------
# modelos (alineados con 06_sensitivity / 04_train_eval)
# -------------------------------------------------------
def make_model(name: str, n_features: int):
    name = name.lower()
    if name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(probability=True, random_state=42, C=1.0,
                        kernel="rbf", gamma="scale"))
        ])
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2,
            random_state=42, n_jobs=-1
        )
    if name == "ann":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=128,
                learning_rate_init=1e-3,
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=42
            ))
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
            model.compile(
                optimizer=keras.optimizers.Adam(1e-3),
                loss="binary_crossentropy",
                metrics=["accuracy", "AUC"]
            )
            return model

        return build()
    raise ValueError(f"Modelo no soportado: {name}")


def class_weights_for(y):
    # balance simple: inverso de frecuencia
    y = np.asarray(y).astype(int)
    p1 = max(np.mean(y == 1), 1e-6)
    w1 = 0.5 / p1
    w0 = 0.5 / (1.0 - p1 + 1e-6)
    return {0: w0, 1: w1}


def fit_model(model_name, model, X_tr, y_tr, X_ev, y_ev):
    model_name = model_name.lower()
    if model_name in ("svm", "rf", "ann"):
        # balance para SVM
        if model_name == "svm":
            if isinstance(model, Pipeline):
                svc = model.get_params()["svc"]
                svc.set_params(class_weight="balanced")
        # ANN no usa sample_weight en esta versión de sklearn; lo dejamos por defecto
        model.fit(X_tr, y_tr)

        def predict_proba_fn(X):
            return model.predict_proba(X)[:, 1]

        def predict_label_fn(X):
            return model.predict(X)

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

        transform_fn = lambda X: X
        return model, predict_proba_fn, predict_label_fn, transform_fn

    raise ValueError(f"Modelo desconocido: {model_name}")

# -------------------------------------------------------
# métrica base (AUC o F1) – por si quieres reportarla
# -------------------------------------------------------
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

# -------------------------------------------------------
# sensibilidad tipo f(x + epsilon)
# -------------------------------------------------------
def compute_epsilons_from_train(X_tr: np.ndarray, eps_frac: float):
    """
    Calcula un epsilon por feature a partir de la variabilidad observada en train.

    Usamos:
      eps_j = eps_frac * IQR_j, donde IQR_j = p75 - p25.
    Si IQR_j es muy pequeño, hacemos fallback a:
      eps_j = eps_frac * max(|x_j|)   (o un mínimo 1e-2 para evitar cero absoluto).
    """
    q25 = np.percentile(X_tr, 25, axis=0)
    q75 = np.percentile(X_tr, 75, axis=0)
    iqr = q75 - q25

    eps = eps_frac * iqr
    # fallback para columnas casi constantes
    very_small = eps < 1e-8
    if np.any(very_small):
        max_abs = np.max(np.abs(X_tr), axis=0)
        # si max_abs es muy pequeño, fijamos un mínimo
        max_abs = np.maximum(max_abs, 1e-2)
        eps[very_small] = eps_frac * max_abs[very_small]

    return eps, q25, q75


def sensitivity_fxe_prob(predict_proba_fn, X_ev: np.ndarray, eps: np.ndarray,
                         clip_min: np.ndarray, clip_max: np.ndarray):
    """
    Para cada feature j:
      - f_base = f(X_ev)
      - f_plus = f(X_ev con x_j + eps_j)
      - f_minus = f(X_ev con x_j - eps_j)

    Importancia_j = media de |f_plus - f_base| y |f_minus - f_base|

    Retorna:
      mean_abs_delta (J,), std_abs_delta (J,), f_base, metric_base (AUC/F1)
    """
    proba_base = predict_proba_fn(X_ev)
    # pred_base solo para informar métrica base
    # (no es necesario para el cálculo de sensibilidad, pero útil para reportar)
    return proba_base


def compute_fxe_importance(predict_proba_fn, predict_label_fn,
                           X_ev: np.ndarray, y_ev: np.ndarray,
                           eps: np.ndarray,
                           clip_min: np.ndarray, clip_max: np.ndarray):
    proba_base = predict_proba_fn(X_ev)
    pred_base = predict_label_fn(X_ev)
    base_score, base_metric_name = pick_metric(y_ev, proba_base, pred_base)

    J = X_ev.shape[1]
    mean_abs_delta = np.zeros(J, dtype=float)
    std_abs_delta = np.zeros(J, dtype=float)

    for j in range(J):
        e = eps[j]
        if e == 0.0:
            mean_abs_delta[j] = 0.0
            std_abs_delta[j] = 0.0
            continue

        # Perturbación +eps
        X_plus = X_ev.copy()
        X_plus[:, j] = np.clip(X_plus[:, j] + e, clip_min[j], clip_max[j])
        proba_plus = predict_proba_fn(X_plus)

        # Perturbación -eps
        X_minus = X_ev.copy()
        X_minus[:, j] = np.clip(X_minus[:, j] - e, clip_min[j], clip_max[j])
        proba_minus = predict_proba_fn(X_minus)

        # Sensibilidad local: cambio medio absoluto en probabilidad
        delta_abs = 0.5 * (np.abs(proba_plus - proba_base) +
                           np.abs(proba_minus - proba_base))
        mean_abs_delta[j] = float(delta_abs.mean())
        std_abs_delta[j] = float(delta_abs.std())

    return mean_abs_delta, std_abs_delta, base_score, base_metric_name

# -------------------------------------------------------
# principal
# -------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Análisis de sensibilidad tipo f(x + epsilon) sobre ventanas (NTHU_DDD)."
    )
    ap.add_argument("--csv", required=True,
                    help="Ruta a windows_*.csv generado por 03_segment_windows.py")
    ap.add_argument("--models", default="rf",
                    help="Modelos separados por coma (svm,rf,ann,cnn)")
    ap.add_argument("--feature-grid", choices=["core", "full"], default="core",
                    help="Conjuntos de features a evaluar (core=core sets, full=core+single)")
    ap.add_argument("--min-valid", type=float, default=0.8,
                    help="Umbral mínimo de valid_ratio para conservar ventanas")
    ap.add_argument("--min-frames", type=int, default=60,
                    help="Mínimo de frames por ventana")
    ap.add_argument("--tag", type=str, default="",
                    help="Etiqueta para nombrar resultados (si se omite, se infiere del nombre del CSV)")
    ap.add_argument("--eps-frac", type=float, default=0.25,
                    help="Factor de escala para epsilon: eps_j = eps_frac * IQR_j (IQR=p75-p25)")
    ap.add_argument("--sample-eval", type=int, default=0,
                    help="Submuestreo de eval para acelerar (0 = sin submuestreo)")
    ap.add_argument("--by-scenario", action="store_true",
                    help="Calcular también sensibilidad f(x+eps) por escenario")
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

    rows_fxe_all = []
    rows_fxe_scn = []

    for model_name in models:
        print(f"[RUN] modelo={model_name}")
        for set_name, cols in features_grid.items():
            print(f"  [SET] feature_set={set_name} (d={len(cols)})")

            Xtr = dtr[cols].values
            ytr = (dtr["label_win"].astype(int).values
                   if "label_win" in dtr.columns else dtr["lbl_drowsiness"].astype(int).values)

            Xev = dev[cols].values
            yev = (dev["label_win"].astype(int).values
                   if "label_win" in dev.columns else dev["lbl_drowsiness"].astype(int).values)

            if len(np.unique(ytr)) < 2 or len(np.unique(yev)) < 2:
                print("    [WARN] Clases insuficientes en train/eval; se omite este set.")
                continue

            model = make_model(model_name, n_features=len(cols))
            if model is None:
                continue

            model, proba_fn, pred_fn, _ = fit_model(model_name, model, Xtr, ytr, Xev, yev)
            if proba_fn is None:
                print("    [WARN] proba_fn es None; se omite este set.")
                continue

            # ---- epsilons a partir de TRAIN
            eps_vec, q25, q75 = compute_epsilons_from_train(Xtr, args.eps_frac)
            clip_min = Xtr.min(axis=0)
            clip_max = Xtr.max(axis=0)

            # ---- sensibilidad global (ALL)
            mean_abs_delta, std_abs_delta, base_score, base_metric_name = compute_fxe_importance(
                proba_fn, pred_fn, Xev, yev, eps_vec, clip_min, clip_max
            )

            for f, mu, sd, e in zip(cols, mean_abs_delta, std_abs_delta, eps_vec):
                rows_fxe_all.append({
                    "tag": tag,
                    "model": model_name,
                    "feature_set": set_name,
                    "scenario": "ALL",
                    "feature": f,
                    "method": "fxe",
                    "eps_frac": float(args.eps_frac),
                    "epsilon": float(e),
                    "importance_mean": float(mu),
                    "importance_std": float(sd),
                    "base_metric": float(base_score),
                    "metric_name": base_metric_name,
                    "n_eval": int(len(yev))
                })

            # ---- sensibilidad por escenario (opcional)
            if args.by_scenario:
                for scn, df_s in dev.groupby("scenario"):
                    Xs = df_s[cols].values
                    ys = (df_s["label_win"].astype(int).values
                          if "label_win" in df_s.columns else df_s["lbl_drowsiness"].astype(int).values)
                    if len(ys) < 5 or len(np.unique(ys)) < 2:
                        continue

                    mean_s, std_s, base_s, mname_s = compute_fxe_importance(
                        proba_fn, pred_fn, Xs, ys, eps_vec, clip_min, clip_max
                    )
                    for f, mu, sd, e in zip(cols, mean_s, std_s, eps_vec):
                        rows_fxe_scn.append({
                            "tag": tag,
                            "model": model_name,
                            "feature_set": set_name,
                            "scenario": scn,
                            "feature": f,
                            "method": "fxe",
                            "eps_frac": float(args.eps_frac),
                            "epsilon": float(e),
                            "importance_mean": float(mu),
                            "importance_std": float(sd),
                            "base_metric": float(base_s),
                            "metric_name": mname_s,
                            "n_eval": int(len(ys))
                        })

    # ---- Guardado
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if rows_fxe_all:
        df_all = pd.DataFrame(rows_fxe_all)
        save_or_append(df_all,
                       RESULTS_DIR / f"sensitivity_fxe_{tag}.csv",
                       key_cols=["tag", "model", "feature_set", "scenario", "feature", "method"])
    if rows_fxe_scn:
        df_scn = pd.DataFrame(rows_fxe_scn)
        save_or_append(df_scn,
                       RESULTS_DIR / f"sensitivity_fxe_by_scenario_{tag}.csv",
                       key_cols=["tag", "model", "feature_set", "scenario", "feature", "method"])

    print("[DONE] Sensitivity f(x+eps) finished.")


if __name__ == "__main__":
    main()
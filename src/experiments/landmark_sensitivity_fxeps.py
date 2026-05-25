# NTHU_DDD/07d_landmark_sensitivity_fxeps.py
# -------------------------------------------------
# Variante de 07c que reemplaza permutation importance
# por un análisis de sensibilidad local tipo f(x +/- eps)
# sobre landmarks crudos (468 puntos -> 936 features).
#
# Entrena la misma red temporal que 07c, calibra con Platt
# y luego:
#   - Para cada landmark k, perturba sus coordenadas (x,y)
#     en toda la ventana con +/- eps (en espacio estandarizado)
#     y mide el cambio promedio en la probabilidad calibrada.
#   - Para pares (i,j), perturba ambos a la vez y calcula un
#     "strength" = effect_pair - max(effect_i, effect_j),
#     análogo a 07c pero usando f(x+eps) en lugar de permutaciones.
#
# Salidas (mismo formato/nombres que 07c):
#  - results/nn_landmarks/nn_predictions_<tag>.csv
#  - results/nn_landmarks/nn_metrics_<tag>.csv
#  - results/nn_landmarks/nn_landmark_importance_<tag>.csv   (ahora = sensibilidad f(x±eps))
#  - results/nn_landmarks/nn_top_landmark_pairs_<tag>.csv    (si --pairs y)
#  - results/nn_landmarks/nn_landmark_clusters_<tag>.csv     (si --pairs y)
#
# Uso típico:
#  python NTHU_DDD/07d_landmark_sensitivity_fxeps.py \
#    --windows NTHU_DDD/windows/windows_win4_hop2.csv \
#    --seq-len 60 --min-valid 0.8 --min-frames 60 \
#    --tag win4_hop2_fxeps \
#    --epochs 10 --batch-size 256 \
#    --eps 0.1 --sens-sample-max 800 \
#    --top-m 30 --pairs y --pairs-max 400 --pair-thr 0.005
# -------------------------------------------------

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import itertools
import random

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

# -------------------- Paths --------------------
from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
FEAT_DIR = resolve_path(PATHS["data"]["features_dir"])
LAND_DIR = resolve_path(PATHS["data"]["landmarks_dir"])
RES_DIR  = resolve_path(PATHS["results"]["results_dir"])
RES_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Reproducibilidad --------------------
def set_all_seeds(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# -------------------- Utils de ventanas --------------------
def load_windows(csv_path: Path, min_valid: float, min_frames: int):
    df = pd.read_csv(csv_path)
    df = df[(df["valid_ratio"] >= min_valid) & (df["n_frames"] >= min_frames)].copy()
    y = df["label_win"].astype(int) if "label_win" in df.columns else df["lbl_drowsiness"].astype(int)
    return df.reset_index(drop=True), y.values

def split_by_flag(df: pd.DataFrame, y: np.ndarray):
    dtr = df[df["dataset_split"]=="train"].copy()
    dev = df[df["dataset_split"]=="eval"].copy()
    y_tr = y[dtr.index]
    y_ev = y[dev.index]
    return dtr.reset_index(drop=True), dev.reset_index(drop=True), y_tr, y_ev

def lmk_cols_for_index(k: int):
    # columnas de x,y para landmark k en el vector flatten (T, 936)
    return [2*k, 2*k+1]

# -------------------- Cache de .npz --------------------
def session_cache_landmarks_npz():
    cache = {}
    def get(video_name: str):
        if video_name in cache:
            return cache[video_name]
        p = LAND_DIR / f"{video_name}.npz"
        if not p.exists():
            return None
        data = np.load(p, allow_pickle=True)
        cache[video_name] = data
        return data
    return get

get_npz = session_cache_landmarks_npz()

# -------------------- Construcción del dataset --------------------
def build_dataset(df: pd.DataFrame, seq_len: int, y_full: np.ndarray):
    X_list, y_list, meta = [], [], []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Ventanas", unit="win"):
        video = str(row["video"])
        start_f = int(row["start_frame"]) if "start_frame" in row else None
        end_f   = int(row["end_frame"])   if "end_frame" in row else None
        if start_f is None or end_f is None:
            fps = float(row["fps_used"])
            start_f = int(round(float(row["start_sec"]) * fps))
            end_f   = int(round(float(row["end_sec"])   * fps))
        mid = (start_f + end_f) // 2
        half = seq_len // 2
        s = max(0, mid - half)
        e = s + seq_len

        npz = get_npz(video)
        if npz is None:
            continue
        LM = npz["landmarks_xy"]  # (Ftot, 468, 2)
        Ftot = LM.shape[0]
        if e > Ftot:
            pad = e - Ftot
            seg = LM[s:Ftot]
            if seg.shape[0] <= 0:
                continue
            last = seg[-1:,:,:]
            seg = np.concatenate([seg, np.repeat(last, pad, axis=0)], axis=0)
        else:
            seg = LM[s:e]  # (T,468,2)

        if seg.shape[0] != seq_len:
            need = seq_len - seg.shape[0]
            first = seg[:1,:,:]
            seg = np.concatenate([np.repeat(first, need, axis=0), seg], axis=0)

        # (T, 468, 2) -> (T, 936)
        seg_xy = seg.reshape((seq_len, -1)).astype(np.float32)

        # Min-max intra-ventana (traslación/escala invariantes)
        xs = seg_xy[:, 0::2]; ys = seg_xy[:, 1::2]
        x_min, x_max = np.nanmin(xs), np.nanmax(xs)
        y_min, y_max = np.nanmin(ys), np.nanmax(ys)
        if (not np.isfinite(x_min)) or (not np.isfinite(x_max)) or x_max <= x_min:
            x_min, x_max = 0.0, 1.0
        if (not np.isfinite(y_min)) or (not np.isfinite(y_max)) or y_max <= y_min:
            y_min, y_max = 0.0, 1.0
        xs = (xs - x_min) / (x_max - x_min)
        ys = (ys - y_min) / (y_max - y_min)
        seg_xy[:, 0::2] = xs
        seg_xy[:, 1::2] = ys
        seg_xy = np.nan_to_num(seg_xy, nan=0.0, posinf=1.0, neginf=0.0)

        X_list.append(seg_xy)
        y_list.append(int(row["label_win"]) if "label_win" in df.columns else int(row["lbl_drowsiness"]))
        meta.append({
            "subject": row["subject"],
            "scenario": row["scenario"],
            "video": row["video"],
            "win_id": int(row["win_id"]),
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
        })
    if not X_list:
        return None, None, None
    X = np.stack(X_list, axis=0)  # (N, T, 936)
    y = np.array(y_list, dtype=np.int32)
    return X, y, meta

# ---- Normalización global (z-score sobre train) ----
def fit_feature_standardizer(X_tr):
    mu = X_tr.reshape(-1, X_tr.shape[-1]).mean(axis=0)
    sd = X_tr.reshape(-1, X_tr.shape[-1]).std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)

def apply_feature_standardizer(X, mu, sd):
    Xn = (X - mu) / sd
    return np.clip(Xn, -5.0, 5.0)

# ---- Data augmentation leve ----
def add_small_noise(X, sigma=0.01):
    if sigma <= 0:
        return X
    noise = np.random.normal(0.0, sigma, size=X.shape).astype(np.float32)
    return X + noise

# -------------------- Modelo --------------------
def build_model(seq_len: int, feat_dim: int):
    inp = keras.Input(shape=(seq_len, feat_dim))
    x = layers.Conv1D(128, 5, padding="same", activation="relu")(inp)
    x = layers.Conv1D(128, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)

    gap = layers.GlobalAveragePooling1D()(x)
    gmp = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([gap, gmp])

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    logit = layers.Dense(1, activation=None, name="logit")(x)
    prob  = layers.Activation("sigmoid", name="prob")(logit)

    model = keras.Model(inp, prob)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="AUC"), "accuracy"]
    )
    logit_model = keras.Model(inp, logit)
    return model, logit_model

def class_weights_for(y):
    pos = np.sum(y==1)
    neg = np.sum(y==0)
    if pos == 0 or neg == 0:
        return None
    w0 = 0.5 * (1.0/neg)
    w1 = 0.5 * (1.0/pos)
    return {0: w0, 1: w1}

def metrics_from(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    out = {
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "prec": precision_score(y_true, pred, zero_division=0),
        "rec": recall_score(y_true, pred, zero_division=0),
    }
    try:
        out["auc"] = roc_auc_score(y_true, proba)
    except Exception:
        out["auc"] = np.nan
    return out

# ---------------- Calibración (Platt scaling) ----------------
class PlattCalibrator:
    def __init__(self):
        self.lr = None

    def fit_from_logits(self, logits: np.ndarray, y: np.ndarray):
        self.lr = LogisticRegression(solver="lbfgs")
        self.lr.fit(logits.reshape(-1,1), y.astype(int))

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        if self.lr is None:
            # fallback: sigmoide directa
            return 1.0/(1.0+np.exp(-logits))
        prob = self.lr.predict_proba(logits.reshape(-1,1))[:,1]
        return prob

# ---------- Sensibilidad f(x +/- eps) a nivel landmarks ----------
def sensitivity_individual_fxeps(
    logit_model,
    calibrator: PlattCalibrator,
    X: np.ndarray,
    eps: float = 0.1,
    sample_max: int | None = None,
    seed: int = 42
):
    """
    Calcula importancia por landmark como cambio medio absoluto
    en probabilidad calibrada cuando se perturba (x,y) del landmark k
    con +/- eps en todo el segmento temporal.

    Devuelve:
      imps: (K,) importancia por landmark
      base_prob_sub: probabilidades base del subset usado
      idx_sub: índices de X usados para el análisis
    """
    rng = np.random.default_rng(seed)
    N, T, F = X.shape
    K = F // 2

    # Subconjunto de ventanas de eval para acelerar
    if sample_max is not None and sample_max > 0 and sample_max < N:
        idx_sub = rng.choice(N, size=sample_max, replace=False)
    else:
        idx_sub = np.arange(N)

    X_sub = X[idx_sub]  # (Ns, T, F)
    Ns = X_sub.shape[0]

    # Prob base (calibradas)
    base_logits = logit_model.predict(X_sub, verbose=0).ravel()
    base_prob = calibrator.transform_logits(base_logits)  # (Ns,)

    imps = np.zeros(K, dtype=np.float32)

    for k in tqdm(range(K), desc="Sensibilidad individual fx±eps", unit="lmk"):
        cols = lmk_cols_for_index(k)

        # Perturbación +eps
        X_plus = X_sub.copy()
        X_plus[:, :, cols] += eps
        logits_plus = logit_model.predict(X_plus, verbose=0).ravel()
        prob_plus = calibrator.transform_logits(logits_plus)

        # Perturbación -eps
        X_minus = X_sub.copy()
        X_minus[:, :, cols] -= eps
        logits_minus = logit_model.predict(X_minus, verbose=0).ravel()
        prob_minus = calibrator.transform_logits(logits_minus)

        # Efecto promedio sobre probabilidad
        delta_plus = np.abs(prob_plus - base_prob)
        delta_minus = np.abs(prob_minus - base_prob)
        effect = 0.5 * (delta_plus + delta_minus)  # (Ns,)

        imps[k] = float(np.mean(effect))

    return imps, base_prob, idx_sub

def sensitivity_pairs_fxeps(
    logit_model,
    calibrator: PlattCalibrator,
    X: np.ndarray,
    base_prob: np.ndarray,
    idx_sub: np.ndarray,
    singles_imp: np.ndarray,
    eps: float = 0.1,
    top_m: int = 30,
    pairs_max: int = 400,
    seed: int = 123
):
    """
    Evalúa sensibilidad conjunta de pares de landmarks (i,j) perturbando
    ambos a la vez (x,y) con +eps, y mide el cambio medio de probabilidad.

    Para cada par:
      effect_pair = mean(|f(x+eps(e_i+e_j)) - f(x)|)
      strength    = effect_pair - max(importance_i, importance_j)

    Retorna lista de tuplas (i, j, strength, effect_pair).
    """
    rng = np.random.default_rng(seed)

    # Ordenar landmarks por importancia individual
    order = np.argsort(-np.nan_to_num(singles_imp, nan=-1e9))
    top = [int(i) for i in order[:min(top_m, len(order))]]

    all_pairs_full = list(itertools.combinations(top, 2))
    if len(all_pairs_full) > pairs_max:
        sel = rng.choice(len(all_pairs_full), size=pairs_max, replace=False)
        all_pairs = [all_pairs_full[int(i)] for i in sel]
    else:
        all_pairs = all_pairs_full

    X_sub = X[idx_sub]  # (Ns, T, F)
    Ns = X_sub.shape[0]

    out = []
    for (i, j) in tqdm(all_pairs, desc="Sensibilidad pares fx+eps", unit="pair"):
        cols = lmk_cols_for_index(i) + lmk_cols_for_index(j)

        X_pair = X_sub.copy()
        X_pair[:, :, cols] += eps
        logits_pair = logit_model.predict(X_pair, verbose=0).ravel()
        prob_pair = calibrator.transform_logits(logits_pair)

        delta_pair = np.abs(prob_pair - base_prob)  # (Ns,)
        effect_pair = float(np.mean(delta_pair))

        drop_i = float(singles_imp[i]) if np.isfinite(singles_imp[i]) else 0.0
        drop_j = float(singles_imp[j]) if np.isfinite(singles_imp[j]) else 0.0
        strength = effect_pair - max(drop_i, drop_j)

        out.append((int(i), int(j), float(strength), float(effect_pair)))

    out.sort(key=lambda t: (t[2], t[3]), reverse=True)
    return out

# ---------- Clústeres a partir de pares ----------
def clusters_from_pairs(pairs, thr=0.005):
    from collections import defaultdict, deque
    adj = defaultdict(set)
    nodes = set()
    for i, j, strength, _effect in pairs:
        if strength >= thr:
            adj[i].add(j); adj[j].add(i)
            nodes.add(i); nodes.add(j)
    clusters = []
    seen = set()
    for u in nodes:
        if u in seen:
            continue
        comp = []
        dq = deque([u]); seen.add(u)
        while dq:
            v = dq.popleft()
            comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    seen.add(w); dq.append(w)
        comp.sort()
        clusters.append(comp)
    clusters.sort(key=lambda c: len(c), reverse=True)
    return clusters

# -------------------- Main --------------------
def main():
    set_all_seeds(1337)

    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, help="CSV windows_*.csv generado por 03")
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)

    # Parámetros de sensibilidad f(x±eps)
    ap.add_argument("--eps", type=float, default=0.1,
                    help="Magnitud de perturbación (espacio estandarizado) para f(x±eps)")
    ap.add_argument("--sens-sample-max", type=int, default=800,
                    help="N máx. de ventanas eval para sensibilidad (0 = todas)")

    # Pares / clusters
    ap.add_argument("--top-m", type=int, default=30, help="Top-M landmarks para pares")
    ap.add_argument("--pairs", type=str, default="n", help="y/n calcula pares y clusters")
    ap.add_argument("--pairs-max", type=int, default=400, help="Máximo de pares evaluados")
    ap.add_argument("--pair-thr", type=float, default=0.005, help="Umbral de 'strength' para clusters")

    args = ap.parse_args()

    csv_path = Path(args.windows)
    tag = args.tag.strip() or csv_path.stem.replace("windows_", "")

    # 1) Carga ventanas y split train/eval
    df_all, y_all = load_windows(csv_path, args.min_valid, args.min_frames)
    dtr, dev, y_tr, y_ev = split_by_flag(df_all, y_all)
    print(f"[INFO] Ventanas -> train: {len(dtr)} | eval: {len(dev)} | test: {len(df_all[df_all['dataset_split']=='test'])}")

    # 2) Construcción de datasets crudos (landmarks normalizados por ventana)
    X_tr_raw, y_tr_ok, meta_tr = build_dataset(dtr, args.seq_len, y_tr)
    X_ev_raw, y_ev_ok, meta_ev = build_dataset(dev, args.seq_len, y_ev)
    if X_tr_raw is None or X_ev_raw is None or X_tr_raw.shape[0] == 0 or X_ev_raw.shape[0] == 0:
        print("[ERR] Dataset insuficiente (¿corriste 02b y hay .npz para esos videos?).")
        return
    print(f"[INFO] Shapes (raw) -> X_tr: {X_tr_raw.shape}, X_ev: {X_ev_raw.shape}")

    # 3) Estandarización global
    mu, sd = fit_feature_standardizer(X_tr_raw)
    X_tr = apply_feature_standardizer(X_tr_raw, mu, sd)
    X_ev = apply_feature_standardizer(X_ev_raw, mu, sd)

    # Data augmentation leve
    X_tr = add_small_noise(X_tr, sigma=0.01)

    F = X_tr.shape[2]

    # 4) Modelo CNN temporal
    model, logit_model = build_model(args.seq_len, F)
    cw = class_weights_for(y_tr_ok)
    es = keras.callbacks.EarlyStopping(
        monitor="val_AUC", mode="max", patience=5, restore_best_weights=True
    )
    model.fit(
        X_tr, y_tr_ok,
        validation_data=(X_ev, y_ev_ok),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        class_weight=cw,
        callbacks=[es]
    )

    # 5) Calibración (Platt) en eval
    logits_ev = logit_model.predict(X_ev, verbose=0).ravel()
    calibrator = PlattCalibrator()
    calibrator.fit_from_logits(logits_ev, y_ev_ok)
    proba_ev = calibrator.transform_logits(logits_ev)

    # Métricas eval (prob calibradas)
    m_ev = metrics_from(y_ev_ok, proba_ev)

    # Guardar predicciones por ventana
    rows_pred = []
    for meta, ytrue, p in zip(meta_ev, y_ev_ok, proba_ev):
        rows_pred.append({
            "tag": tag,
            "subject": meta["subject"],
            "scenario": meta["scenario"],
            "video": meta["video"],
            "win_id": meta["win_id"],
            "start_sec": meta["start_sec"],
            "end_sec": meta["end_sec"],
            "y_true": int(ytrue),
            "score": float(p)  # probabilidad calibrada
        })
    pd.DataFrame(rows_pred).to_csv(RES_DIR / f"nn_predictions_{tag}.csv", index=False)
    print(f"[SAVE] {RES_DIR / f'nn_predictions_{tag}.csv'}")

    # Guardar métricas
    pd.DataFrame([{
        "tag": tag,
        "acc": m_ev["acc"],
        "f1": m_ev["f1"],
        "prec": m_ev["prec"],
        "rec": m_ev["rec"],
        "auc": m_ev["auc"],
        "seq_len": args.seq_len
    }]).to_csv(RES_DIR / f"nn_metrics_{tag}.csv", index=False)
    print(f"[SAVE] {RES_DIR / f'nn_metrics_{tag}.csv'}")

    # 6) Sensibilidad individual f(x±eps) por landmark
    imps, base_prob_sub, idx_sub = sensitivity_individual_fxeps(
        logit_model, calibrator,
        X_ev,
        eps=float(args.eps),
        sample_max=(args.sens_sample_max if args.sens_sample_max > 0 else None),
        seed=123
    )

    df_imp = pd.DataFrame({
        "tag": tag,
        "feat_idx": np.arange(F//2, dtype=int),
        "importance": imps
    })
    # IMPORTANTE: ahora 'importance' = cambio medio de probabilidad por f(x±eps),
    # no "drop de AUC por permutación".
    df_imp.to_csv(RES_DIR / f"nn_landmark_importance_{tag}.csv", index=False)
    print(f"[SAVE] {RES_DIR / f'nn_landmark_importance_{tag}.csv'}")

    # 7) Pares & clusters (opcional) usando f(x+eps) conjunta
    if args.pairs.lower().startswith("y") and (args.top_m is not None) and args.top_m > 1:
        pairs = sensitivity_pairs_fxeps(
            logit_model, calibrator,
            X_ev,
            base_prob=base_prob_sub,
            idx_sub=idx_sub,
            singles_imp=imps,
            eps=float(args.eps),
            top_m=int(args.top_m),
            pairs_max=int(args.pairs_max),
            seed=777
        )
        if pairs:
            df_pairs = pd.DataFrame([{
                "tag": tag,
                "lmk_i": i,
                "lmk_j": j,
                # strength: efecto conjunto extra por encima del mejor individual
                "strength": float(strength),
                # pair_drop_auc: aquí es "effect_pair" = cambio medio de probabilidad
                "pair_drop_auc": float(effect_pair)
            } for (i, j, strength, effect_pair) in pairs])
            df_pairs.to_csv(RES_DIR / f"nn_top_landmark_pairs_{tag}.csv", index=False)
            print(f"[SAVE] {RES_DIR / f'nn_top_landmark_pairs_{tag}.csv'}")

            clusters = clusters_from_pairs([(i, j, s, _e) for (i, j, s, _e) in pairs],
                                           thr=float(args.pair_thr))
            rows_clus = []
            for cid, comp in enumerate(clusters):
                rows_clus.append({
                    "tag": tag,
                    "cluster_id": cid,
                    "size": len(comp),
                    "members": " ".join(map(str, comp))
                })
            if rows_clus:
                pd.DataFrame(rows_clus).to_csv(RES_DIR / f"nn_landmark_clusters_{tag}.csv", index=False)
                print(f"[SAVE] {RES_DIR / f'nn_landmark_clusters_{tag}.csv'}")

    print("[DONE] 07d sensibilidad f(x±eps) sobre landmarks finalizado.")

if __name__ == "__main__":
    main()
# NTHU_DDD/07c_landmark_permutation.py
# -------------------------------------------------
# Entrena una red temporal sobre secuencias (x,y) de 468 landmarks (F=936),
# calcula importancia por permutación (individual, pares y clusters),
# y calibra las probabilidades con Platt scaling para evitar "scores" pegados.
#
# Salidas (sin cambiar nombres/formatos):
#  - results/nn_landmarks/nn_predictions_<tag>.csv
#  - results/nn_landmarks/nn_metrics_<tag>.csv
#  - results/nn_landmarks/nn_landmark_importance_<tag>.csv
#  - results/nn_landmarks/nn_top_landmark_pairs_<tag>.csv    (si --pairs y)
#  - results/nn_landmarks/nn_landmark_clusters_<tag>.csv     (si --pairs y)
#
# Uso típico:
#  python NTHU_DDD/07c_landmark_permutation.py \
#    --windows NTHU_DDD/features/windows_win4_hop2.csv \
#    --seq-len 60 --min-valid 0.8 --min-frames 60 \
#    --tag win4_hop2 \
#    --epochs 10 --batch-size 256 --n-repeats 3 \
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

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, log_loss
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

# -------------------- Utils --------------------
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
    return [2*k, 2*k+1]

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
        LM = npz["landmarks_xy"]  # (F, 468, 2)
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

        # Min-max por ventana (como antes), robusto a traslación/escala
        xs = seg_xy[:, 0::2]; ys = seg_xy[:, 1::2]
        x_min, x_max = np.nanmin(xs), np.nanmax(xs)
        y_min, y_max = np.nanmin(ys), np.nanmax(ys)
        if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
            x_min, x_max = 0.0, 1.0
        if not np.isfinite(y_min) or not np.isfinite(y_max) or y_max <= y_min:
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
    # mean/std sobre ejes (N,T) para cada feature
    mu = X_tr.reshape(-1, X_tr.shape[-1]).mean(axis=0)
    sd = X_tr.reshape(-1, X_tr.shape[-1]).std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)

def apply_feature_standardizer(X, mu, sd):
    Xn = (X - mu) / sd
    # clamp suave para estabilidad
    return np.clip(Xn, -5.0, 5.0)

# ---- Data augmentation leve (ruido) para entrenamiento ----
def add_small_noise(X, sigma=0.01):
    if sigma <= 0: return X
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
    x = layers.Concatenate()([gap, gmp])  # un poco más de capacidad sin costo alto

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
    # extractor de logit para calibración
    logit_model = keras.Model(inp, logit)
    return model, logit_model

def class_weights_for(y):
    pos = np.sum(y==1)
    neg = np.sum(y==0)
    if pos==0 or neg==0:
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

    @staticmethod
    def _logit(p, eps=1e-6):
        p = np.clip(p, eps, 1.0 - eps)
        return np.log(p/(1.0-p))

    def fit_from_logits(self, logits: np.ndarray, y: np.ndarray):
        # LR sobre 1D logit -> prob calibrada
        self.lr = LogisticRegression(solver="lbfgs")
        self.lr.fit(logits.reshape(-1,1), y.astype(int))

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        if self.lr is None:
            # sin calibración, usar sigmoide directa
            return 1.0/(1.0+np.exp(-logits))
        prob = self.lr.predict_proba(logits.reshape(-1,1))[:,1]
        return prob

# ---------- Permutation importance ----------
def permute_columns_inplace(X, cols, idx_perm):
    X[:, :, cols] = X[idx_perm, :, :][:, :, cols]
    return X

def permutation_importance_individual(model, logit_model, calibrator, X, y, n_repeats=3, sample_max=None, seed=42):
    rng = np.random.default_rng(seed)
    N, T, F = X.shape
    K = F // 2

    base_logits = logit_model.predict(X, verbose=0).ravel()
    base_proba  = calibrator.transform_logits(base_logits)
    try:
        base_auc = roc_auc_score(y, base_proba)
    except Exception:
        base_auc = np.nan

    if sample_max and sample_max < N:
        idx_base = rng.choice(N, size=sample_max, replace=False)
    else:
        idx_base = np.arange(N)

    imps = np.zeros(K, dtype=np.float32)
    for k in tqdm(range(K), desc="Permutation landmarks", unit="lmk"):
        cols = lmk_cols_for_index(k)
        drops = []
        for _ in range(n_repeats):
            if sample_max and sample_max < N:
                idx = rng.choice(N, size=sample_max, replace=False)
            else:
                idx = idx_base
            idx_perm = rng.permutation(idx)
            Xp = X[idx].copy()
            # reindexar perm: queremos Xp[todos] reemplazado por X[idx_perm]
            # np.argsort para mapear posiciones
            inv = np.argsort(np.arange(len(idx_perm)))
            # En realidad basta permutar con un índice global del subset:
            order = np.array(idx_perm, copy=True)
            Xp = permute_columns_inplace(Xp, cols, np.argsort(order))  # estable
            logits = logit_model.predict(Xp, verbose=0).ravel()
            proba = calibrator.transform_logits(logits)
            try:
                auc = roc_auc_score(y[idx], proba)
            except Exception:
                auc = np.nan
            drops.append(base_auc - auc if np.isfinite(base_auc) and np.isfinite(auc) else np.nan)
        drops = np.array(drops, dtype=np.float32)
        imps[k] = np.nanmean(drops)
    return imps, base_auc

def permutation_importance_pairs(logit_model, calibrator, X, y, singles_imp, top_m=30, pairs_max=400, n_repeats=2, seed=123):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    order = np.argsort(-np.nan_to_num(singles_imp, nan=-1e9))
    top = [int(i) for i in order[:min(top_m, len(order))]]
    all_pairs_full = list(itertools.combinations(top, 2))
    if len(all_pairs_full) > pairs_max:
        sel = rng.choice(len(all_pairs_full), size=pairs_max, replace=False)
        all_pairs = [all_pairs_full[int(i)] for i in sel]
    else:
        all_pairs = all_pairs_full

    base_logits = logit_model.predict(X, verbose=0).ravel()
    base_proba  = calibrator.transform_logits(base_logits)
    try:
        base_auc = roc_auc_score(y, base_proba)
    except Exception:
        base_auc = np.nan

    out = []
    for (i, j) in tqdm(all_pairs, desc="Permutation pairs", unit="pair"):
        cols = lmk_cols_for_index(i) + lmk_cols_for_index(j)
        drops = []
        for _ in range(n_repeats):
            idx = rng.permutation(N)
            Xp = X.copy()
            Xp = permute_columns_inplace(Xp, cols, idx)
            logits = logit_model.predict(Xp, verbose=0).ravel()
            proba = calibrator.transform_logits(logits)
            try:
                auc = roc_auc_score(y, proba)
            except Exception:
                auc = np.nan
            drops.append(base_auc - auc if np.isfinite(base_auc) and np.isfinite(auc) else np.nan)
        drop_pair = float(np.nanmean(drops))
        drop_i = float(singles_imp[i]) if np.isfinite(singles_imp[i]) else 0.0
        drop_j = float(singles_imp[j]) if np.isfinite(singles_imp[j]) else 0.0
        strength = drop_pair - max(drop_i, drop_j)
        out.append((int(i), int(j), float(strength), float(drop_pair)))
    out.sort(key=lambda t: (t[2], t[3]), reverse=True)
    return out

def clusters_from_pairs(pairs, thr=0.005):
    from collections import defaultdict, deque
    adj = defaultdict(set)
    nodes = set()
    for i, j, strength, _drop in pairs:
        if strength >= thr:
            adj[i].add(j); adj[j].add(i)
            nodes.add(i); nodes.add(j)
    clusters = []
    seen = set()
    for u in nodes:
        if u in seen: continue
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
    ap.add_argument("--windows", required=True)
    ap.add_argument("--seq-len", type=int, default=60)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-repeats", type=int, default=3, help="repeticiones permutación individual")
    ap.add_argument("--top-m", type=int, default=30, help="Top-M para pares")
    ap.add_argument("--pairs", type=str, default="n", help="y/n calcula pares")
    ap.add_argument("--pairs-max", type=int, default=400, help="máximo de pares")
    ap.add_argument("--pair-thr", type=float, default=0.005, help="umbral clusters")
    args = ap.parse_args()

    csv_path = Path(args.windows)
    tag = args.tag.strip() or csv_path.stem.replace("windows_", "")

    df_all, y_all = load_windows(csv_path, args.min_valid, args.min_frames)
    dtr, dev, y_tr, y_ev = split_by_flag(df_all, y_all)
    print(f"[INFO] Ventanas -> train: {len(dtr)} | eval: {len(dev)} | test: {len(df_all[df_all['dataset_split']=='test'])}")

    # datasets crudos (con min-max por ventana)
    X_tr_raw, y_tr_ok, meta_tr = build_dataset(dtr, args.seq_len, y_tr)
    X_ev_raw, y_ev_ok, meta_ev = build_dataset(dev, args.seq_len, y_ev)
    if X_tr_raw is None or X_ev_raw is None or X_tr_raw.shape[0]==0 or X_ev_raw.shape[0]==0:
        print("[ERR] Dataset insuficiente (¿corriste 02b/03 y hay landmarks para esos videos?).")
        return
    print(f"[INFO] Shapes (raw) -> X_tr: {X_tr_raw.shape}, X_ev: {X_ev_raw.shape}")

    # estandarización global por feature usando solo train
    mu, sd = fit_feature_standardizer(X_tr_raw)
    X_tr = apply_feature_standardizer(X_tr_raw, mu, sd)
    X_ev = apply_feature_standardizer(X_ev_raw, mu, sd)

    # data augmentation leve (solo train)
    X_tr = add_small_noise(X_tr, sigma=0.01)

    F = X_tr.shape[2]

    # modelo
    model, logit_model = build_model(args.seq_len, F)
    cw = class_weights_for(y_tr_ok)
    es = keras.callbacks.EarlyStopping(monitor="val_AUC", mode="max", patience=5, restore_best_weights=True)
    model.fit(
        X_tr, y_tr_ok,
        validation_data=(X_ev, y_ev_ok),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        class_weight=cw,
        callbacks=[es]
    )

    # -------- Calibración (Platt) en eval --------
    logits_ev = logit_model.predict(X_ev, verbose=0).ravel()
    calibrator = PlattCalibrator()
    calibrator.fit_from_logits(logits_ev, y_ev_ok)
    proba_ev = calibrator.transform_logits(logits_ev)

    # métricas y predicciones (calibradas)
    m_ev = metrics_from(y_ev_ok, proba_ev)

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

    # -------- Importancia individual (con proba calibrada) --------
    imps, base_auc = permutation_importance_individual(
        model, logit_model, calibrator,
        X_ev, y_ev_ok,
        n_repeats=args.n_repeats, sample_max=None, seed=123
    )
    df_imp = pd.DataFrame({
        "tag": tag,
        "feat_idx": np.arange(F//2, dtype=int),
        "importance": imps
    })
    df_imp.to_csv(RES_DIR / f"nn_landmark_importance_{tag}.csv", index=False)
    print(f"[SAVE] {RES_DIR / f'nn_landmark_importance_{tag}.csv'}")

    # -------- Pares & Clusters (opcional) --------
    if args.pairs.lower().startswith("y") and (args.top_m is not None) and args.top_m > 1:
        pairs = permutation_importance_pairs(
            logit_model, calibrator,
            X_ev, y_ev_ok, imps,
            top_m=int(args.top_m),
            pairs_max=int(args.pairs_max),
            n_repeats=max(1, args.n_repeats//2),
            seed=777
        )
        if pairs:
            df_pairs = pd.DataFrame([{
                "tag": tag, "lmk_i": i, "lmk_j": j,
                "strength": float(strength),
                "pair_drop_auc": float(drop_pair)
            } for (i,j,strength,drop_pair) in pairs])
            df_pairs.to_csv(RES_DIR / f"nn_top_landmark_pairs_{tag}.csv", index=False)
            print(f"[SAVE] {RES_DIR / f'nn_top_landmark_pairs_{tag}.csv'}")

            clusters = clusters_from_pairs([(i,j,s,_d) for (i,j,s,_d) in pairs], thr=float(args.pair_thr))
            rows_clus = []
            for cid, comp in enumerate(clusters):
                rows_clus.append({"tag": tag, "cluster_id": cid, "size": len(comp), "members": " ".join(map(str, comp))})
            if rows_clus:
                pd.DataFrame(rows_clus).to_csv(RES_DIR / f"nn_landmark_clusters_{tag}.csv", index=False)
                print(f"[SAVE] {RES_DIR / f'nn_landmark_clusters_{tag}.csv'}")

    print("[DONE] 07c permutation sobre landmarks finalizado.")

if __name__ == "__main__":
    main()
"""
03_segment_windows.py
Segmentación temporal por ventanas y extracción de métricas agregadas.

- Lee TODOS los CSV de NTHU_DDD/features (salvo windows_all.csv) o uno específico.
- Respeta fps por video desde la columna 'fps_used'.
- Produce un CSV por video en NTHU_DDD/windows y un combinado en NTHU_DDD/features/windows_all.csv.
- Etiqueta de ventana: usa lbl_drowsiness (unificada) con ratio y binaria (>=0.5 -> 1).

Métricas por ventana:
  perclos, blinks_per_min (transiciones open->closed), mcd_sec,
  mar_mean, mar_max, time_mar_high_sec,
  eyecurv_mean, eyecurv_max, time_eyecurv_high_sec,
  tilt_abs_mean (|pitch|), tilt_var, tilt_time_high_sec, yaw_range,
  ear_mean, ear_std, eye_valid_ratio, valid_ratio, label_ratio, label_win,
  umbrales y baselines (ear_close_thr, ear_open_thr, mar_high_thr, ear_baseline, mar_baseline)

Requisitos columnas de entrada (por 02):
  ['frame','ear','mar','conf','pitch_deg','yaw_deg','roll_deg','eye_valid',
   'eyecurv_a','eyecurv_valid','subject','scenario','dataset_split','clip_type',
   'video','lbl_drowsiness','lbl_eye','lbl_head','lbl_mouth','lbl_mixing_drowsiness','fps_used']
"""

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
FEATURES_DIR = resolve_path(PATHS["data"]["features_dir"])
WINDOWS_DIR = resolve_path(PATHS["data"]["windows_dir"])

REQ_COLS = [
    "frame","ear","mar","conf","pitch_deg","yaw_deg","roll_deg","eye_valid",
    "eyecurv_a","eyecurv_valid","subject","scenario","dataset_split","clip_type",
    "video","lbl_drowsiness","fps_used"
]

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_features_csvs(single: str = ""):
    ensure_dir(FEATURES_DIR)
    files = []
    if single:
        p = FEATURES_DIR / f"{single}.csv" if not single.endswith(".csv") else FEATURES_DIR / single
        if p.exists():
            files = [p]
        else:
            # también aceptar nombre exacto del archivo en features/
            p2 = PATHS / single
            if p2.exists():
                files = [p2]
    else:
        files = sorted([p for p in FEATURES_DIR.glob("*.csv") if p.name != "windows_all.csv"])
    return files

# -------- umbrales robustos por video --------
def robust_thresholds(ear_vals, mar_vals):
    """Calcula baselines/umbrales robustos a partir de valores válidos (no-nan)."""
    ev = ear_vals[~np.isnan(ear_vals)]
    mv = mar_vals[~np.isnan(mar_vals)]

    # Baselines: percentil alto/bajo
    ear_base = float(np.percentile(ev, 80)) if ev.size else np.nan
    mar_base = float(np.percentile(mv, 50)) if mv.size else np.nan

    # Umbrales:
    # - EAR: close (bajo) y open (alto) con márgenes
    ear_close_thr = float(np.percentile(ev, 20)) if ev.size else np.nan
    ear_open_thr  = float(np.percentile(ev, 70)) if ev.size else np.nan
    # - MAR alto
    mar_high_thr  = float(np.percentile(mv, 80)) if mv.size else np.nan

    return ear_close_thr, ear_open_thr, mar_high_thr, ear_base, mar_base

# -------- utilidades de ventanas --------
def slice_windows(n_frames: int, win_len: int, hop_len: int):
    """Genera (start_idx, end_idx_exclusive) con paso hop_len."""
    out = []
    if win_len <= 0 or hop_len <= 0 or n_frames <= 0:
        return out
    s = 0
    while s + win_len <= n_frames:
        out.append((s, s + win_len))
        s += hop_len
    return out

def count_blinks_bool(closed_bool: np.ndarray, fps: float) -> (float, float):
    """
    Aproxima #parpadeos como número de transiciones open->closed en la ventana.
    Devuelve (blinks_per_min, mcd_sec) donde mcd_sec es la mayor racha de 'closed'.
    """
    if closed_bool.size == 0:
        return 0.0, 0.0
    # transiciones open->closed (0->1)
    trans = np.logical_and(closed_bool[1:] == 1, closed_bool[:-1] == 0).sum()
    # mcd (max consecutive duration closed)
    if closed_bool.any():
        # longitudes de rachas de 1s
        diffs = np.diff(np.concatenate(([0], closed_bool.view(np.int8), [0])))
        run_starts = np.where(diffs == 1)[0]
        run_ends   = np.where(diffs == -1)[0]
        if len(run_starts) and len(run_ends):
            run_lengths = (run_ends - run_starts)
            mcd_sec = float(run_lengths.max() / max(fps, 1e-6))
        else:
            mcd_sec = 0.0
    else:
        mcd_sec = 0.0

    # tasa por minuto
    dur_sec = closed_bool.size / max(fps, 1e-6)
    blinks_per_min = float(trans) * (60.0 / max(dur_sec, 1e-6))
    return blinks_per_min, mcd_sec

def compute_window_metrics(df_win: pd.DataFrame,
                           ear_close_thr: float, ear_open_thr: float,
                           mar_high_thr: float,
                           ear_base: float, mar_base: float,
                           fps: float) -> dict:
    n = len(df_win)
    if n == 0:
        return {}

    # Validaciones
    conf = df_win["conf"].to_numpy(dtype=float, copy=False)
    valid_ratio = float((conf > 0.5).mean()) if n else 0.0

    eye_valid = df_win["eye_valid"].to_numpy(dtype=float, copy=False) if "eye_valid" in df_win else np.zeros(n)
    eye_valid_ratio = float((eye_valid > 0.5).mean()) if n else 0.0

    # EAR
    ear = df_win["ear"].to_numpy(dtype=float, copy=False)
    ear_mean = float(np.nanmean(ear)) if np.isfinite(ear).any() else 0.0
    ear_std  = float(np.nanstd(ear))  if np.isfinite(ear).any() else 0.0

    # PERCLOS, blinks, MCD
    if np.isnan(ear_close_thr):
        perclos = 0.0
        blinks_per_min = 0.0
        mcd_sec = 0.0
    else:
        closed = (ear < ear_close_thr).astype(np.int8)
        perclos = float(closed.mean())
        blinks_per_min, mcd_sec = count_blinks_bool(closed, fps)

    # MAR
    mar = df_win["mar"].to_numpy(dtype=float, copy=False)
    mar_mean = float(np.nanmean(mar)) if np.isfinite(mar).any() else 0.0
    mar_max  = float(np.nanmax(mar))  if np.isfinite(mar).any() else 0.0
    if np.isnan(mar_high_thr):
        time_mar_high_sec = 0.0
    else:
        time_mar_high_sec = float(((mar > mar_high_thr).sum()) / max(fps, 1e-6))

    # Curvatura párpado
    eyecurv = df_win["eyecurv_a"].to_numpy(dtype=float, copy=False)
    eyecurv_valid = df_win["eyecurv_valid"].to_numpy(dtype=float, copy=False) if "eyecurv_valid" in df_win else np.zeros(n)
    eyecurv_mean = float(np.nanmean(eyecurv)) if np.isfinite(eyecurv).any() else 0.0
    eyecurv_max  = float(np.nanmax(eyecurv))  if np.isfinite(eyecurv).any() else 0.0

    # Umbral alto de curvatura como percentil 80 de los válidos en la ventana
    valid_mask = np.isfinite(eyecurv) & (eyecurv_valid > 0.5)
    if valid_mask.any():
        curv_thr = float(np.percentile(eyecurv[valid_mask], 80))
        time_eyecurv_high_sec = float(((eyecurv > curv_thr).sum()) / max(fps, 1e-6))
    else:
        time_eyecurv_high_sec = 0.0

    # Pose
    pitch = df_win["pitch_deg"].to_numpy(dtype=float, copy=False)
    yaw   = df_win["yaw_deg"].to_numpy(dtype=float, copy=False)
    # roll = df_win["roll_deg"] (no lo agregamos como métrica agregada por ahora)

    # Manejo de NaNs
    pitch = pitch[np.isfinite(pitch)]
    yaw   = yaw[np.isfinite(yaw)]

    tilt_abs_mean = float(np.mean(np.abs(pitch))) if pitch.size else 0.0
    tilt_var      = float(np.var(pitch)) if pitch.size else 0.0
    # umbral alto de tilt (|pitch| > 15°)
    tilt_high_thr = 15.0
    if pitch.size:
        time_tilt_high_sec = float(((np.abs(pitch) > tilt_high_thr).sum()) / max(fps, 1e-6))
    else:
        time_tilt_high_sec = 0.0

    yaw_range = float((np.nanmax(yaw) - np.nanmin(yaw))) if yaw.size else 0.0

    return dict(
        perclos=perclos,
        blinks_per_min=blinks_per_min,
        mcd_sec=mcd_sec,
        mar_mean=mar_mean,
        mar_max=mar_max,
        time_mar_high_sec=time_mar_high_sec,
        eyecurv_mean=eyecurv_mean,
        eyecurv_max=eyecurv_max,
        time_eyecurv_high_sec=time_eyecurv_high_sec,
        tilt_abs_mean=tilt_abs_mean,
        tilt_var=tilt_var,
        tilt_time_high_sec=time_tilt_high_sec,
        yaw_range=yaw_range,
        ear_mean=ear_mean,
        ear_std=ear_std,
        eye_valid_ratio=eye_valid_ratio,
        valid_ratio=valid_ratio,
        ear_close_thr=ear_close_thr,
        ear_open_thr=ear_open_thr,
        mar_high_thr=mar_high_thr,
        ear_baseline=ear_base,
        mar_baseline=mar_base,
    )

def process_video_csv(csv_path: Path, win_s: float, hop_s: float, fps_override: float = 0.0) -> Path:
    df = pd.read_csv(csv_path)
    # Validación de columnas
    missing = [c for c in REQ_COLS if c not in df.columns]
    if missing:
        print(f"ℹ️  Skipping '{csv_path.name}' (faltan columnas: {missing})")
        return None

    # fps del propio archivo
    fps_series = df.get("fps_used", pd.Series([30.0]*len(df)))
    try:
        fps = float(fps_series.iloc[0])
    except Exception:
        fps = 30.0
    if fps_override and fps_override > 0:
        fps = float(fps_override)

    # conversiones numéricas seguras
    for col in ["ear","mar","conf","pitch_deg","yaw_deg","roll_deg","eyecurv_a"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "eye_valid" in df.columns:
        df["eye_valid"] = pd.to_numeric(df["eye_valid"], errors="coerce").fillna(0)

    # Baselines/umbrales por video
    ear_close_thr, ear_open_thr, mar_high_thr, ear_base, mar_base = robust_thresholds(
        df["ear"].to_numpy(dtype=float),
        df["mar"].to_numpy(dtype=float)
    )

    # Tamaños de ventana (en frames)
    win_len = max(int(round(win_s * fps)), 1)
    hop_len = max(int(round(hop_s * fps)), 1)

    n_frames = len(df)
    windows = slice_windows(n_frames, win_len, hop_len)
    if not windows:
        print(f"ℹ️  Skipping '{csv_path.name}' (sin ventanas: n={n_frames}, win_len={win_len}, hop_len={hop_len})")
        return None

    # salida
    ensure_dir(WINDOWS_DIR)
    out_name = f"{csv_path.stem}_win{int(win_s)}s_hop{int(hop_s)}s.csv"
    out_csv = WINDOWS_DIR / out_name

    rows = []
    # para etiqueta de ventana
    if "lbl_drowsiness" in df.columns:
        labels = df["lbl_drowsiness"].to_numpy(dtype=float, copy=False)
    else:
        labels = np.zeros(n_frames, dtype=float)

    # Metadatos del video
    subject  = str(df["subject"].iloc[0]) if "subject" in df.columns else ""
    scenario = str(df["scenario"].iloc[0]) if "scenario" in df.columns else ""
    split    = str(df["dataset_split"].iloc[0]) if "dataset_split" in df.columns else ""
    clip     = str(df["clip_type"].iloc[0]) if "clip_type" in df.columns else ""
    video_id = str(df["video"].iloc[0]) if "video" in df.columns else csv_path.stem

    for wid, (s, e) in enumerate(windows):
        df_win = df.iloc[s:e]
        # métricas
        m = compute_window_metrics(
            df_win,
            ear_close_thr, ear_open_thr, mar_high_thr,
            ear_base, mar_base,
            fps=fps
        )
        # etiqueta
        lbl_seg = labels[s:e]
        label_ratio = float((lbl_seg == 1).mean()) if lbl_seg.size else 0.0
        label_win   = int(label_ratio >= 0.5)

        rows.append(dict(
            video=video_id,
            subject=subject,
            scenario=scenario,
            dataset_split=split,
            clip_type=clip,
            fps_used=fps,
            win_id=wid,
            start_frame=int(df_win["frame"].iloc[0]),
            end_frame=int(df_win["frame"].iloc[-1]),
            start_sec=float(df_win["frame"].iloc[0]/max(fps,1e-6)),
            end_sec=float(df_win["frame"].iloc[-1]/max(fps,1e-6)),
            n_frames=int(len(df_win)),
            label_ratio=label_ratio,
            label_win=label_win,
            **m
        ))

    out_df = pd.DataFrame(rows, columns=[
        "video","subject","scenario","dataset_split","clip_type","fps_used",
        "win_id","start_frame","end_frame","start_sec","end_sec","n_frames",
        "ear_close_thr","ear_open_thr","mar_high_thr","ear_baseline","mar_baseline",
        "perclos","blinks_per_min","mcd_sec",
        "mar_mean","mar_max","time_mar_high_sec",
        "eyecurv_mean","eyecurv_max","time_eyecurv_high_sec",
        "tilt_abs_mean","tilt_var","tilt_time_high_sec","yaw_range",
        "ear_mean","ear_std","eye_valid_ratio","valid_ratio",
        "label_ratio","label_win"
    ])
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    return out_csv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default="", help="Nombre base del CSV en features (con o sin .csv).")
    ap.add_argument("--all", action="store_true", help="Procesa todos los CSV de features/")
    ap.add_argument("--win", type=float, default=4.0, help="Tamaño de ventana en segundos (float).")
    ap.add_argument("--hop", type=float, default=2.0, help="Salto entre ventanas en segundos (float).")
    ap.add_argument("--fps", type=float, default=0.0, help="Override de fps (0=usar fps_used de cada video).")
    args = ap.parse_args()

    csvs = load_features_csvs(args.video if not args.all else "")
    if args.all and not csvs:
        print("ℹ️  No hay CSVs en features/ para procesar.")
        return
    if (not args.all) and not csvs:
        print(f"ℹ️  No se encontró el archivo solicitado en features/: {args.video}")
        return

    ensure_dir(WINDOWS_DIR)
    out_list = []
    for p in tqdm(csvs, desc="Videos", unit="vid"):
        # Saltar el combinado si existiera (por si alguien lo dejó en features/)
        if p.name == "windows_all.csv":
            print(f"ℹ️  Skipping '{p.name}'")
            continue
        out = process_video_csv(p, win_s=args.win, hop_s=args.hop, fps_override=args.fps)
        if out:
            out_list.append(out)

    # Unir todo en features/windows_all.csv
    if out_list:
        dfs = []
        for p in out_list:
            try:
                dfs.append(pd.read_csv(p))
            except Exception:
                pass
        if dfs:
            combo = pd.concat(dfs, ignore_index=True)
            combo_out = FEATURES_DIR / "windows_all.csv"
            combo.to_csv(combo_out, index=False, encoding="utf-8")
            print(f"✅ Guardado combinado: {combo_out}")
    print("✔️  Segmentación por ventanas finalizada.")

if __name__ == "__main__":
    main()
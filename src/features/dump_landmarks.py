# -*- coding: utf-8 -*-
"""
02b_dump_landmarks.py
---------------------
Vuelca landmarks crudos (468 puntos MediaPipe) por frame para cada set de frames.

Salidas por video en:
  NTHU_DDD/features/landmarks/<carpeta_frames>.npz

Contenido del .npz:
  - landmarks_xy: (T, 468, 2) float32 en píxeles (NaN si no hay rostro)
  - conf: (T,) float32 en {0.0, 1.0}
  - meta: dict con subject, scenario, clip_type, dataset_split, fps_used, n_frames, video

Uso:
  python NTHU_DDD/02b_dump_landmarks.py --all
  python NTHU_DDD/02b_dump_landmarks.py --video 001_glasses_sleepyCombination
  python NTHU_DDD/02b_dump_landmarks.py --video 010_night_glasses_nightglasses_mix --limit 300
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
FRAMES_DIR = resolve_path(PATHS["data"]["frames_dir"])
FEATURES_DIR = resolve_path(PATHS["data"]["features_dir"])
LANDMARKS_DIR = resolve_path(PATHS["data"]["landmarks_dir"])
SPLITS_DIR = resolve_path(PATHS["splits"]["splits_dir"])

from src.features.utils_features import FaceTracker

SCN_NORMALS = {"glasses", "noglasses", "night_glasses", "night_noglasses", "sunglasses"}

# -------------------- util --------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def pad3(x: str) -> str:
    x = x.strip()
    m = re.match(r"^0*(\d+)$", x)
    if not m:
        return x.zfill(3) if x.isdigit() else x
    return f"{int(m.group(1)):03d}"

def load_subject_lists():
    def read_list(p: Path):
        if p.exists():
            raw = [s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
            return {pad3(s) for s in raw}
        return set()
    train = read_list(SPLITS_DIR / "subjects_train.txt")
    eval_ = read_list(SPLITS_DIR / "subjects_eval.txt")
    test  = read_list(SPLITS_DIR / "subjects_test.txt")
    return train, eval_, test

def parse_frames_dirname(name: str):
    """
    Formatos soportados (ya normalizados en tu proyecto):
      - <subj>_<scenario>_<clip>  (p.ej. 001_glasses_sleepyCombination)
      - para night: 010_night_glasses_nightglasses_mix, etc.
    """
    m = re.match(r"^(?P<subj>\d{3})_(?P<scn>glasses|noglasses|night_glasses|night_noglasses|sunglasses)_(?P<clip>.+)$", name)
    if not m:
        return None, None, None
    return m.group("subj"), m.group("scn"), m.group("clip")

def infer_split_from_subject(subject: str, S_train, S_eval, S_test):
    subj3 = pad3(subject)
    if subj3 in S_train: return "train"
    if subj3 in S_eval:  return "eval"
    if subj3 in S_test:  return "test"
    return "unknown"

def load_meta(frames_dir: Path):
    meta_path = frames_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    n_fs = len(list(frames_dir.glob("frame_*.jpg")))
    meta["frames_saved_fs"] = n_fs
    return meta

def list_frame_paths(frames_dir: Path, limit: int = 0):
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if limit and limit > 0:
        frames = frames[:limit]
    return frames

def scan_all_frames_dirs():
    if not FRAMES_DIR.exists():
        return []
    return sorted([d for d in FRAMES_DIR.iterdir()
                   if d.is_dir() and re.match(r"^\d{3}_(glasses|noglasses|night_glasses|night_noglasses|sunglasses)_.+$", d.name)])

# -------------------- core --------------------
def dump_landmarks_for_video(frames_dir: Path, limit: int, S_train, S_eval, S_test) -> Path | None:
    subject, scenario, clip = parse_frames_dirname(frames_dir.name)
    if subject is None or scenario not in SCN_NORMALS:
        print(f"[SKIP] Carpeta de frames no reconocida: {frames_dir.name}")
        return None

    dataset_split = infer_split_from_subject(subject, S_train, S_eval, S_test)
    meta = load_meta(frames_dir)
    fps_used = float(meta.get("fps_meta_used") or meta.get("fps_reported") or 30.0)

    frame_paths = list_frame_paths(frames_dir, limit=limit)
    if not frame_paths:
        print(f"[WARN] Sin frames en: {frames_dir}")
        return None

    # Preasignación: no sabemos T exacto si hay limit, pero sí tras listar
    T = len(frame_paths)
    L = 468  # MediaPipe con refine_landmarks=True suele devolver 478/468; nos quedamos con 468 estándar
    landmarks_xy = np.full((T, L, 2), np.nan, dtype=np.float32)
    conf = np.zeros((T,), dtype=np.float32)

    tracker = FaceTracker(confidence=0.5)

    for i, fpath in enumerate(tqdm(frame_paths, desc=f"[{frames_dir.name}] landmarks", unit="f", leave=False)):
        img = cv2.imread(str(fpath))
        if img is None:
            continue
        ok, pts, c = tracker.get_landmarks(img)
        if not ok or pts is None:
            continue
        # A veces MP puede devolver >468 si está activado iris; quedémonos con min(len, 468)
        n = min(len(pts), L)
        landmarks_xy[i, :n, :] = pts[:n]
        conf[i] = float(c)

    # Guardar
    ensure_dir(LANDMARKS_DIR)
    out_npz = LANDMARKS_DIR / f"{frames_dir.name}.npz"
    meta_out = {
        "subject": subject,
        "scenario": scenario,
        "clip_type": clip,
        "dataset_split": dataset_split,
        "video": frames_dir.name,
        "fps_used": float(fps_used),
        "n_frames": int(len(frame_paths)),
        "frames_dir": str(frames_dir.resolve())
    }
    np.savez_compressed(out_npz,
                        landmarks_xy=landmarks_xy,
                        conf=conf,
                        meta=json.dumps(meta_out, ensure_ascii=False))
    print(f"[OK] Guardado landmarks: {out_npz.name}")
    return out_npz

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Procesa todas las carpetas en frames/")
    ap.add_argument("--video", type=str, default="", help="Nombre exacto de carpeta en frames/")
    ap.add_argument("--limit", type=int, default=0, help="Límite de frames por video (0 = sin límite)")
    args = ap.parse_args()

    S_train, S_eval, S_test = load_subject_lists()

    if args.all:
        jobs = scan_all_frames_dirs()
    elif args.video:
        # permitir que pasen nombre exacto (p. ej. 001_glasses_sleepyCombination)
        jobs = [d for d in scan_all_frames_dirs() if d.name == args.video]
        if not jobs:
            print(f"[ERR] No encontré frames para: {args.video}")
            sys.exit(1)
    else:
        print("Usa --all o --video <carpeta_frames>")
        sys.exit(0)

    for frames_dir in tqdm(jobs, desc="Videos", unit="vid"):
        dump_landmarks_for_video(frames_dir, limit=args.limit, S_train=S_train, S_eval=S_eval, S_test=S_test)

    print("[DONE] Volcado de landmarks completado.")

if __name__ == "__main__":
    main()
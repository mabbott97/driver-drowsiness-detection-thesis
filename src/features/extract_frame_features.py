# NTHU_DDD/02_landmarks_features.py

import argparse
from pathlib import Path
import re
import json
import csv
import sys
import cv2
import numpy as np
from tqdm import tqdm

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

FRAMES_DIR = resolve_path(PATHS["data"]["frames_dir"])
FEATURES_DIR = resolve_path(PATHS["data"]["features_dir"])
SPLITS_DIR = resolve_path(PATHS["splits"]["splits_dir"])

TESTING_DIR = resolve_path(
    PATHS["data"]["dataset"]["testing_dir"]
)

TE_ROOT = resolve_path(
    PATHS["data"]["dataset"]["training_evaluation_dir"]
)

TRAIN_DIRS = [
    resolve_path(p)
    for p in PATHS["data"]["dataset"]["training_dirs"]
]

EVAL_DIRS = [
    resolve_path(p)
    for p in PATHS["data"]["dataset"]["evaluation_dirs"]
]

from src.features.utils_features import (
    FaceTracker,
    compute_ear,
    compute_mar,
    compute_head_pose_degrees,
    eyelid_curvature_sobel_ext,
)

SCN_NORMALS = {"glasses", "noglasses", "night_glasses", "night_noglasses", "sunglasses"}

# ---------- utilidades ----------
def pad3(x: str) -> str:
    x = x.strip()
    m = re.match(r"^0*(\d+)$", x)
    if not m:
        return x.zfill(3) if x.isdigit() else x
    return f"{int(m.group(1)):03d}"

def norm_scenario_token(s: str) -> str:
    s = s.lower()
    return s.replace("nightglasses", "night_glasses").replace("nightnoglasses", "night_noglasses")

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
    m = re.match(r"^(?P<subj>\d{3})_(?P<scn>[^_]+(?:_[^_]+)?)_(?P<clip>.+)$", name)
    if not m:
        return None, None, None
    subj = m.group("subj")
    scn  = norm_scenario_token(m.group("scn"))
    clip = m.group("clip")
    return subj, scn, clip

def infer_split_from_subject(subject: str, S_train, S_eval, S_test):
    subj3 = pad3(subject)
    if subj3 in S_train: return "train"
    if subj3 in S_eval:  return "eval"
    if subj3 in S_test:  return "test"
    return "unknown"

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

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

# ---------- lectura de labels ----------
def _read_label_vec_charwise(txt_path: str, n_frames: int, dbg_tag: str) -> np.ndarray:
    if not txt_path:
        return np.zeros(n_frames, dtype=int)

    p = Path(txt_path)
    if not p.exists():
        print(f"[WARN] {dbg_tag}: no existe {p}")
        return np.zeros(n_frames, dtype=int)

    try:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        digits = [int(ch) for ch in raw if ch.isdigit()]
        if not digits:
            toks = re.findall(r"-?\d+", raw)
            if toks:
                digits = [int(t) for t in toks]
        if not digits:
            print(f"[WARN] {dbg_tag}: archivo vacío {p.name}, se rellena con 0")
            return np.zeros(n_frames, dtype=int)

        vec = digits
        if len(vec) != n_frames:
            if len(vec) > n_frames:
                print(f"[WARN] {dbg_tag}: labels({len(vec)}) > frames({n_frames}), truncando.")
                vec = vec[:n_frames]
            else:
                last = vec[-1] if vec else 0
                print(f"[WARN] {dbg_tag}: labels({len(vec)}) < frames({n_frames}), padding con {last}.")
                vec = vec + [last] * (n_frames - len(vec))
        return np.array(vec, dtype=int)
    except Exception as e:
        print(f"[WARN] {dbg_tag}: error leyendo {p}: {e}")
        return np.zeros(n_frames, dtype=int)

def _scenario_variants(scn: str):
    base = norm_scenario_token(scn)
    no_us = base.replace("_", "")
    with_us = base if "_" in base else base  # ya normalizado
    return {base, no_us, with_us}

def find_training_label_files(subject: str, scenario_norm: str, clip_type: str):
    subj3 = pad3(subject)
    scen_keys = _scenario_variants(scenario_norm)
    ctok = clip_type.lower()
    out = {"drowsiness": "", "eye": "", "head": "", "mouth": ""}

    pat = re.compile(rf"^{re.escape(subj3)}_{re.escape(ctok)}_(drowsiness|eye|head|mouth)\.txt$")

    for base in TRAIN_DIRS:
        for sk in scen_keys:
            subj_dir = base / subj3 / sk
            if not subj_dir.exists():
                continue
            for t in subj_dir.glob("*.txt"):
                m = pat.match(t.name.lower())
                if not m:
                    continue
                k = m.group(1)
                if not out[k]:
                    out[k] = str(t.resolve())
        if all(out.values()):
            return out

    for k, v in out.items():
        if not v:
            print(f"[WARN] TRAIN labels faltantes: subj={subj3} scen={scenario_norm} clip={clip_type} tipo={k}")
    return out

def find_eval_label_files(subject: str, scenario_norm: str):
    """
    Evaluation: acepta con/sin prefijo de sujeto. Busca en carpeta del sujeto
    y opcional subcarpeta del escenario.
    """
    subj3 = pad3(subject)
    scen_keys = _scenario_variants(scenario_norm)

    def _rgx(which, sk):
        if which == "mixing_drowsiness":
            core = rf"{re.escape(sk)}_mixing_drowsiness\.txt$"
        else:
            core = rf"{re.escape(sk)}_{which}\.txt$"
        return re.compile(rf"^(?:{re.escape(subj3)}_)?{core}")

    out = {"mixing_drowsiness": "", "eye": "", "head": "", "mouth": ""}

    for base in EVAL_DIRS:
        subj_dir = base / subj3
        if not subj_dir.exists():
            continue
        candidates = list(subj_dir.glob("*.txt"))
        for sk in scen_keys:
            scen_dir = subj_dir / sk
            if scen_dir.exists():
                candidates += list(scen_dir.glob("*.txt"))

        for sk in scen_keys:
            pat_map = {
                "mixing_drowsiness": _rgx("mixing_drowsiness", sk),
                "eye": _rgx("eye", sk),
                "head": _rgx("head", sk),
                "mouth": _rgx("mouth", sk),
            }
            for t in candidates:
                name = t.name.lower()
                for key, rgx in pat_map.items():
                    if not out[key] and rgx.match(name):
                        out[key] = str(t.resolve())
            if all(out.values()):
                break

    for k, v in out.items():
        if not v:
            print(f"[WARN] EVAL labels faltantes: subj={subj3} scen={scenario_norm} tipo={k}")
    return out

def find_testing_label_file(subject: str, scenario_norm: str):
    """
    Busca EXÁCTAMENTE: labels/<scenario_norm>/{subj3}_{scenario_norm}_mixing_drowsiness.txt
    Fallback: labels/wh/{subj3}_*mixing_drowsiness.txt (elige el que contenga el token del escenario).
    """
    subj3 = pad3(subject)
    scen = norm_scenario_token(scenario_norm)
    exact = PATHS / "labels" / scen / f"{subj3}_{scen}_mixing_drowsiness.txt"
    if exact.exists():
        return str(exact.resolve())

    # fallback wh
    wh_dir = PATHS/ "labels" / "wh"
    if wh_dir.exists():
        candidates = list(wh_dir.glob(f"{subj3}_*_mixing_drowsiness.txt"))
        if candidates:
            scen_tokens = _scenario_variants(scen)
            def _score(pth: Path):
                nm = pth.name.lower()
                return max(int(tok in nm) for tok in scen_tokens)
            candidates.sort(key=_score, reverse=True)
            return str(candidates[0].resolve())

    print(f"[WARN] TEST labels: no encontré mixing_drowsiness para subj={subj3} scen={scen}")
    return ""

def load_label_vectors_for_frames(n_frames: int, dataset_split: str, subject: str, scenario: str, clip_type: str):
    # Unificación: lbl_drowsiness = drowsiness (train) o mixing_drowsiness (eval/test)
    lbl_drows = np.zeros(n_frames, dtype=int)
    eye       = np.zeros(n_frames, dtype=int)
    head      = np.zeros(n_frames, dtype=int)
    mouth     = np.zeros(n_frames, dtype=int)

    if dataset_split == "train":
        paths = find_training_label_files(subject, scenario, clip_type)
        lbl_drows = _read_label_vec_charwise(paths.get("drowsiness",""), n_frames, f"TRAIN/{subject}/{scenario}/{clip_type}/drowsiness")
        eye       = _read_label_vec_charwise(paths.get("eye",""),        n_frames, f"TRAIN/{subject}/{scenario}/{clip_type}/eye")
        head      = _read_label_vec_charwise(paths.get("head",""),       n_frames, f"TRAIN/{subject}/{scenario}/{clip_type}/head")
        mouth     = _read_label_vec_charwise(paths.get("mouth",""),      n_frames, f"TRAIN/{subject}/{scenario}/{clip_type}/mouth")

    elif dataset_split == "eval":
        paths = find_eval_label_files(subject, scenario)
        lbl_drows = _read_label_vec_charwise(paths.get("mixing_drowsiness",""), n_frames, f"EVAL/{subject}/{scenario}/mixing")
        eye       = _read_label_vec_charwise(paths.get("eye",""),               n_frames, f"EVAL/{subject}/{scenario}/eye")
        head      = _read_label_vec_charwise(paths.get("head",""),              n_frames, f"EVAL/{subject}/{scenario}/head")
        mouth     = _read_label_vec_charwise(paths.get("mouth",""),             n_frames, f"EVAL/{subject}/{scenario}/mouth")

    elif dataset_split == "test":
        p = find_testing_label_file(subject, scenario)
        lbl_drows = _read_label_vec_charwise(p, n_frames, f"TEST/{subject}/{scenario}/mixing")

    else:
        print(f"[WARN] Split 'unknown' para sujeto={subject} (¿en splits?). Se devuelven 0s.")

    return lbl_drows, eye, head, mouth

# ---------- procesamiento ----------
def process_one_frames_dir(frames_dir: Path, limit: int, S_train, S_eval, S_test) -> Path:
    meta = load_meta(frames_dir)
    subject, scenario, clip = parse_frames_dirname(frames_dir.name)
    if subject is None or scenario not in SCN_NORMALS:
        print(f"[SKIP] Carpeta no reconocida: {frames_dir.name}")
        return None

    dataset_split = infer_split_from_subject(subject, S_train, S_eval, S_test)
    if dataset_split == "unknown":
        print(f"[WARN] Split 'unknown' para {frames_dir.name}. Revisa splits (IDs 3 dígitos).")

    fps_used = float(meta.get("fps_meta_used") or meta.get("fps_reported") or 30.0)
    frames = list_frame_paths(frames_dir, limit=limit)
    if not frames:
        print(f"[WARN] Sin frames: {frames_dir}")
        return None

    n_total = len(list_frame_paths(frames_dir, limit=0))
    lbl_drows, lbl_eye, lbl_head, lbl_mouth = load_label_vectors_for_frames(
        n_frames=n_total,
        dataset_split=dataset_split,
        subject=subject,
        scenario=scenario,
        clip_type=clip
    )

    out_csv = FEATURES_DIR / f"{frames_dir.name}.csv"
    ensure_dir(FEATURES_DIR)
    tracker = FaceTracker(confidence=0.5)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "frame",
            "ear","mar","conf",
            "pitch_deg","yaw_deg","roll_deg",
            "eye_valid",
            "eyecurv_a","eyecurv_valid",
            "subject","scenario","dataset_split","clip_type","video",
            "lbl_drowsiness","lbl_eye","lbl_head","lbl_mouth",
            "fps_used"
        ])

        for idx, img_path in enumerate(tqdm(frames, desc=f"[{frames_dir.name}] frames", unit="f", leave=False)):
            d = int(lbl_drows[idx]) if idx < len(lbl_drows) else 0
            e = int(lbl_eye[idx])   if idx < len(lbl_eye)   else 0
            h = int(lbl_head[idx])  if idx < len(lbl_head)  else 0
            m = int(lbl_mouth[idx]) if idx < len(lbl_mouth) else 0

            img = cv2.imread(str(img_path))
            if img is None:
                w.writerow([idx,"","",0.0,"","","",0,"",0,
                            subject, scenario, dataset_split, clip, frames_dir.name,
                            d,e,h,m,f"{fps_used:.3f}"])
                continue

            ok, lm, conf = tracker.get_landmarks(img)
            if not ok:
                w.writerow([idx,"","",0.0,"","","",0,"",0,
                            subject, scenario, dataset_split, clip, frames_dir.name,
                            d,e,h,m,f"{fps_used:.3f}"])
                continue

            ear = compute_ear(lm)
            mar = compute_mar(lm)
            pitch, yaw, roll = compute_head_pose_degrees(lm)
            eye_valid = 1 if (ear is not None and not np.isnan(ear)) else 0

            eyecurv_a, eyecurv_valid = "", 0
            try:
                ec = eyelid_curvature_sobel_ext(img, lm)
                if ec is not None and not (isinstance(ec, float) and np.isnan(ec)):
                    eyecurv_a = float(ec); eyecurv_valid = 1
            except Exception:
                pass

            w.writerow([
                idx,
                f"{ear:.10f}" if ear is not None and not np.isnan(ear) else "",
                f"{mar:.10f}" if mar is not None and not np.isnan(mar) else "",
                f"{float(conf):.3f}",
                f"{float(pitch):.6f}" if pitch is not None else "",
                f"{float(yaw):.6f}" if yaw is not None else "",
                f"{float(roll):.6f}" if roll is not None else "",
                eye_valid,
                f"{float(eyecurv_a):.10f}" if eyecurv_valid else "",
                eyecurv_valid,
                subject, scenario, dataset_split, clip, frames_dir.name,
                d,e,h,m,
                f"{fps_used:.3f}"
            ])

    print(f"[OK] Guardado: {out_csv.name}")
    return out_csv

def scan_all_frames_dirs():
    if not FRAMES_DIR.exists():
        return []
    return sorted([d for d in FRAMES_DIR.iterdir()
                   if d.is_dir() and re.match(r"^\d{3}_[^_]+(?:_[^_]+)?_.+$", d.name)])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default="", help="Nombre de carpeta en frames/, p.ej. 010_night_glasses_nightglasses_mix")
    ap.add_argument("--all", action="store_true", help="Procesa todas las carpetas en frames/")
    ap.add_argument("--limit", type=int, default=0, help="Límite de frames por video (0 = sin límite)")
    args = ap.parse_args()

    S_train, S_eval, S_test = load_subject_lists()

    if args.all:
        jobs = scan_all_frames_dirs()
    elif args.video:
        jobs = [d for d in scan_all_frames_dirs() if d.name == args.video or d.name.endswith("_"+args.video)]
        if not jobs:
            print(f"[ERR] No encontré frames para: {args.video}")
            sys.exit(1)
    else:
        print("Usa --all o --video <carpeta_frames>")
        sys.exit(0)

    for frames_dir in tqdm(jobs, desc="Videos", unit="vid"):
        process_one_frames_dir(frames_dir, limit=args.limit, S_train=S_train, S_eval=S_eval, S_test=S_test)

    print("[DONE] Extracción de features + labels por frame completada.")

if __name__ == "__main__":
    main()
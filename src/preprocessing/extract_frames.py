"""
01_extract_frames.py  (versión con stem único sujeto+escenario+clip)

Extrae frames y guarda meta por video. Evita colisiones en Training/Evaluation
construyendo un stem: <subject>_<scenario>_<clip> a partir de la RUTA completa.
Corrige lectura de meta antiguos (sin fps_meta_used).

Uso:
  python NTHU_DDD/01_extract_frames.py --all
  python NTHU_DDD/01_extract_frames.py --video 001_glasses_yawning
"""

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Optional, Tuple, List

import cv2

VIDEO_EXTS = [".mp4", ".MP4", ".avi", ".AVI", ".mov", ".MOV", ".mkv", ".MKV"]

# ------------------ Helpers ------------------

def infer_scenario_from_path(path: Path) -> str:
    v = str(path).lower()
    if "sunglasses" in v or "sun_glasses" in v or "sun-glasses" in v:
        return "sunglasses"
    if "night" in v and "glass" in v:
        return "night_glasses"
    if "night" in v:
        return "night_noglasses"
    if "noglasses" in v or "no_glasses" in v or "non_glasses" in v or "no-glasses" in v:
        return "noglasses"
    if "glasses" in v:
        return "glasses"
    return "unknown"

def expected_fps_for_scenario(scenario: str) -> float:
    return 15.0 if ("night" in (scenario or "").lower()) else 30.0

def parse_subject_from_anywhere(video_path: Path) -> str:
    """
    Intenta obtener el id del sujeto desde:
      1) nombre del archivo (prefijo de 3 dígitos)
      2) carpetas padre con nombre de 3 dígitos
      3) primera coincidencia de 3 dígitos en la ruta
    """
    stem = video_path.stem
    m = re.match(r"^(\d{3})", stem)
    if m:
        return m.group(1)
    for par in video_path.parents:
        pm = re.match(r"^(\d{3})$", par.name)
        if pm:
            return pm.group(1)
    m2 = re.search(r"(\d{3})", str(video_path))
    return m2.group(1) if m2 else stem  # último recurso

def detect_dataset_split(video_path: Path) -> str:
    v = str(video_path).lower()
    if "testing" in v:
        return "testing"
    if "evaluation" in v or "eval" in v:
        return "evaluation"
    if "training" in v or "train" in v:
        return "training"
    return "unknown"

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ------------------ Descubrimiento de videos ------------------

def _iter_videos_under(root: Path) -> List[Path]:
    if not root.exists():
        return []
    out = []
    for ext in VIDEO_EXTS:
        out.extend(root.rglob(f"*{ext}"))
    return sorted(set(p.resolve() for p in out))

def _scan_and_log(root: Path, label: str, acc: set) -> int:
    found = _iter_videos_under(root)
    added = 0
    for p in found:
        if p not in acc:
            acc.add(p)
            added += 1
    print(f"[SCAN] {label}: {root}  ->  nuevos: {added}")
    return added

def _directories_like(root: Path, must_contain: List[str]) -> List[Path]:
    if not root.exists():
        return []
    toks = [t.lower() for t in must_contain]
    out = []
    for p in root.rglob("*"):
        if p.is_dir():
            name = p.name.lower()
            if all(tok in name for tok in toks):
                out.append(p)
    return out

def list_candidate_videos_robust(base_dir: Path, extra_roots: List[Path]) -> List[Path]:
    videos = set()
    _scan_and_log(base_dir, "videos-dir", videos)

    proj = base_dir.parent if base_dir.name.lower() == "videos" else base_dir

    # Testing
    _scan_and_log(proj / "Testing_Dataset", "testing-root", videos)

    # Variantes train/eval conocidas
    variants = [
        proj / "Training_Evaluation_Dataset",
        proj / "Training_Evaluation-Dataset",
        proj / "Training Evaluation Dataset",
        proj / "training_evaluation_dataset",
        proj / "training_evaluation-dataset",
        proj / "training evaluation dataset",
    ]
    for root in variants:
        _scan_and_log(root, "train-eval-root (variant)", videos)
        _scan_and_log(root / "Training Dataset", "train-subdir (variant)", videos)
        _scan_and_log(root / "Evaluation Dataset", "eval-subdir (variant)", videos)
        _scan_and_log(root / "Training", "train-subdir (short)", videos)
        _scan_and_log(root / "Evaluation", "eval-subdir (short)", videos)

    # Genéricos (cubre Training_Dataset, Evaluation_Dataset)
    for d in _directories_like(proj, ["training", "dataset"]):
        _scan_and_log(d, "train-dir (generic)", videos)
    for d in _directories_like(proj, ["evaluation", "dataset"]):
        _scan_and_log(d, "eval-dir (generic)", videos)

    # Extra
    for er in extra_roots:
        _scan_and_log(er, "extra-root", videos)

    videos_list = sorted(videos)
    print(f"[INFO] Total videos encontrados: {len(videos_list)}")
    return videos_list

# ------------------ Stem ÚNICO (sujeto + escenario + clip) ------------------

def build_unique_stem(video_path: Path) -> str:
    """
    Devuelve un stem canónico: <subject>_<scenario>_<clip>
    - subject: detectado desde el path (carpetas padre/archivo)
    - scenario: inferido por ruta
    - clip: nombre del archivo sin extensión, saneado
    """
    subject = parse_subject_from_anywhere(video_path)
    scenario = infer_scenario_from_path(video_path)
    clip = re.sub(r"[^a-zA-Z0-9_\-]+", "_", video_path.stem)
    return f"{subject}_{scenario}_{clip}"

# ------------------ Extracción ------------------

def extract_frames(
    video_path: Path,
    out_root: Path,
    every: int = 1,
    resize_width: Optional[int] = None,
    overwrite: bool = False,
) -> Tuple[int, float, Tuple[int,int]]:
    stem = build_unique_stem(video_path)
    out_dir = out_root / stem
    img_tmpl = out_dir / "frame_{:06d}.jpg"
    meta_path = out_dir / "meta.json"

    if out_dir.exists() and not overwrite:
        # compatibilidad con metas antiguos
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing = len(list(out_dir.glob("frame_*.jpg")))
            fps_val = meta.get("fps_meta_used",
                        meta.get("fps_reported",
                        meta.get("fps", 0.0)))  # fallback a 'fps' legacy
            return existing, float(fps_val), (meta.get("width", 0), meta.get("height", 0))
        except Exception:
            pass  # reescribe

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir video: {video_path}")

    fps_reported = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    scenario = infer_scenario_from_path(video_path)
    subject  = parse_subject_from_anywhere(video_path)
    split    = detect_dataset_split(video_path)

    fps_expected = expected_fps_for_scenario(scenario)
    fps_meta_used = fps_reported if (fps_reported and fps_reported > 1.0) else fps_expected

    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame_idx % every) == 0:
            img = frame
            if resize_width and resize_width > 0 and orig_w > 0:
                scale = resize_width / float(orig_w)
                new_h = int(round(orig_h * scale))
                img = cv2.resize(img, (resize_width, new_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_tmpl).format(frame_idx), img)
            saved += 1
        frame_idx += 1

    cap.release()

    meta = {
        "video_path": str(video_path),
        "stem": stem,
        "split": split,
        "scenario": scenario,
        "subject": subject,
        "fps_reported": float(fps_reported if fps_reported else 0.0),
        "fps_expected": float(fps_expected),
        "fps_meta_used": float(fps_meta_used),
        "width": orig_w,
        "height": orig_h,
        "frames_total": frame_idx,
        "frames_saved": saved,
        "every": every,
        "resize_width": resize_width,
        "opencv_version": cv2.__version__,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return saved, float(fps_meta_used), (orig_w, orig_h)

# ------------------ CLI ------------------

def main():
    ap = argparse.ArgumentParser(description="Extracción de frames para NTHU-DDD (Train/Eval/Test).")
    ap.add_argument("--videos-dir", type=str, default="NTHU_DDD/videos",
                    help="Directorio base inicial. Se escanean además rutas conocidas de Train/Eval/Testing.")
    ap.add_argument("--out-dir", type=str, default="NTHU_DDD/frames",
                    help="Directorio de salida para los frames.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="Procesa todos los videos encontrados recursivamente.")
    g.add_argument("--video", type=str, help="Stem o ruta a un video específico (sin extensión).")
    ap.add_argument("--every", type=int, default=1, help="Guardar 1 de cada N frames.")
    ap.add_argument("--resize-width", type=int, default=0, help="Ancho de redimensionado. 0 = sin redimensionar.")
    ap.add_argument("--overwrite", action="store_true", help="Reescribir si el directorio de salida existe.")
    ap.add_argument("--extra-roots", type=str, default="", help="Rutas adicionales separadas por ';'.")
    args = ap.parse_args()

    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    ensure_dir(out_dir)

    extra_roots = [Path(p.strip()).resolve() for p in args.extra_roots.split(";") if p.strip()]
    videos: List[Path] = []

    if args.all:
        videos = list_candidate_videos_robust(videos_dir, extra_roots)
        if not videos:
            warnings.warn("No se encontraron videos. Revisa rutas o usa --extra-roots.")
    else:
        v_arg = Path(args.video)
        if v_arg.exists():
            videos = [v_arg.resolve()]
        else:
            candidates = []
            for ext in VIDEO_EXTS:
                candidates += list(videos_dir.rglob(f"{args.video}{ext}"))
            proj = videos_dir.parent if videos_dir.name.lower() == "videos" else videos_dir
            candidates += list((proj / "Testing_Dataset").rglob(f"{args.video}*"))
            for root in [
                proj / "Training_Evaluation_Dataset",
                proj / "Training_Evaluation-Dataset",
                proj / "Training Evaluation Dataset",
                proj / "training_evaluation_dataset",
                proj / "training_evaluation-dataset",
                proj / "training evaluation dataset",
            ]:
                candidates += list(root.rglob(f"{args.video}*"))
            for er in extra_roots:
                candidates += list(er.rglob(f"{args.video}*"))
            candidates = [c for c in candidates if c.suffix in VIDEO_EXTS]
            if not candidates:
                raise FileNotFoundError(f"No se encontró el video '{args.video}'.")
            videos = [candidates[0].resolve()]

    print(f"[INFO] Videos a procesar: {len(videos)}")
    total_saved = 0

    for vp in videos:
        try:
            saved, fps_used, wh = extract_frames(
                vp, out_root=out_dir, every=args.every,
                resize_width=(args.resize_width if args.resize_width > 0 else None),
                overwrite=args.overwrite
            )
            print(f"  - {vp.name}: guardados={saved} | fps_meta_used={fps_used:.2f} | size={wh[0]}x{wh[1]}")
            total_saved += saved
        except Exception as ex:
            warnings.warn(f"[WARN] Falló {vp}: {ex}")

    print(f"[DONE] Frames exportados: {total_saved}")

if __name__ == "__main__":
    main()
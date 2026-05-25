"""
01b_downsample_frames.py

Genera versiones degradadas de los frames ya extraídos por 01_extract_frames.py,
para estudiar la sensibilidad del pipeline a la calidad de imagen.

En lugar de leer los videos originales, recorre las carpetas de frames
(<subject>_<scenario>_<clip>) bajo un directorio base (por defecto NTHU_DDD/frames),
aplica un downsampling espacial (pooling) seguido de un reescalado al tamaño original,
y guarda el resultado en otro directorio (por defecto NTHU_DDD/frames_q050).

El meta.json original se copia casi intacto, añadiendo campos que indican la
escala de degradación aplicada.

Uso típico:
  python NTHU_DDD/01b_downsample_frames.py --all --scale 0.5
  python NTHU_DDD/01b_downsample_frames.py --video 001_glasses_yawning --scale 0.25
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import List

import cv2

# ------------------ Config base ------------------

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
FRAMES_DIR = resolve_path(PATHS["data"]["frames_dir"])

# ------------------ Helpers ------------------


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_frame_dirs(frames_root: Path) -> List[Path]:
    """
    Devuelve una lista de carpetas hijas bajo frames_root que contengan
    al menos un frame_*.jpg. Asumimos que cada una corresponde a un video
    procesado por 01_extract_frames.py.
    """
    if not frames_root.exists():
        raise FileNotFoundError(f"No existe frames_root: {frames_root}")

    out = []
    for p in frames_root.iterdir():
        if p.is_dir():
            has_frames = any(p.glob("frame_*.jpg"))
            if has_frames:
                out.append(p.resolve())
    out = sorted(out)
    print(f"[INFO] Carpetas de frames detectadas en {frames_root}: {len(out)}")
    return out


def select_frame_dirs(frames_root: Path, video_arg: str) -> List[Path]:
    """
    Selecciona una o más carpetas de frames a partir de un argumento tipo
    'video' (stem), similar a 01_extract_frames pero trabajando sobre frames.

    - Si video_arg es un path válido a carpeta -> se usa directamente.
    - Si no, se buscan subcarpetas cuyo nombre contenga video_arg.
    """
    cand = []

    # 1) ¿es ruta directa a carpeta?
    p = Path(video_arg)
    if p.exists() and p.is_dir():
        cand = [p.resolve()]
    else:
        # 2) buscar por nombre dentro de frames_root
        for d in frames_root.iterdir():
            if d.is_dir() and video_arg in d.name:
                cand.append(d.resolve())

    if not cand:
        raise FileNotFoundError(
            f"No se encontraron carpetas de frames que coincidan con '{video_arg}' "
            f"bajo {frames_root}"
        )

    if len(cand) > 1:
        print("[WARN] Múltiples carpetas coinciden; se usarán todas:")
        for c in cand:
            print(f"   - {c.name}")

    return sorted(cand)


def downsample_and_save_image(src_path: Path, dst_path: Path, scale: float) -> bool:
    """
    Lee un frame, lo reduce de tamaño por 'scale' y luego lo reescala al tamaño original.
    Esto simula menor resolución efectiva (pooling) manteniendo el mismo tamaño en píxeles.
    """
    img = cv2.imread(str(src_path))
    if img is None:
        print(f"[WARN] No se pudo leer imagen: {src_path}")
        return False

    h, w = img.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    # Downsample (bueno para reducir resolución)
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Upsample de vuelta a tamaño original (pierde detalle, pero conserva shape)
    degraded = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst_path), degraded)
    if not ok:
        print(f"[WARN] No se pudo escribir imagen: {dst_path}")
        return False
    return True


def copy_and_update_meta(src_dir: Path, dst_dir: Path, scale: float):
    """
    Copia meta.json (si existe) y añade información sobre la degradación.
    No toca fps_meta_used ni otros campos clave que usa 02_landmarks_features.py.
    """
    src_meta = src_dir / "meta.json"
    dst_meta = dst_dir / "meta.json"

    meta = {}
    if src_meta.exists():
        try:
            meta = json.loads(src_meta.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Error leyendo meta.json en {src_dir.name}: {e}")
            meta = {}

    meta["quality_downsample_scale"] = float(scale)
    meta["quality_source_frames_dir"] = str(src_dir.resolve())
    meta["quality_degraded_from"] = "downsample+upsample"

    dst_meta.parent.mkdir(parents=True, exist_ok=True)
    dst_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def process_one_frames_dir(src_dir: Path, dst_root: Path, scale: float, overwrite: bool) -> int:
    """
    Procesa una carpeta de frames: <subject>_<scenario>_<clip>.
    Genera la carpeta homóloga en dst_root y escribe ahí los frames degradados.
    Retorna el número de frames procesados.
    """
    dst_dir = dst_root / src_dir.name
    if dst_dir.exists() and not overwrite:
        print(f"[SKIP] {dst_dir} ya existe (usa --overwrite para rehacer).")
        return 0

    ensure_dir(dst_dir)

    # copiar/actualizar meta.json
    copy_and_update_meta(src_dir, dst_dir, scale=scale)

    frames = sorted(src_dir.glob("frame_*.jpg"))
    if not frames:
        print(f"[WARN] Sin frames en {src_dir}")
        return 0

    count_ok = 0
    for f in frames:
        dst_f = dst_dir / f.name
        if downsample_and_save_image(f, dst_f, scale=scale):
            count_ok += 1

    print(f"  - {src_dir.name}: frames procesados={count_ok}")
    return count_ok

# ------------------ CLI ------------------


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Genera versiones degradadas de los frames extraídos (downsample+upsample) "
            "para estudiar la sensibilidad del pipeline a la calidad de imagen."
        )
    )
    ap.add_argument(
        "--frames-dir",
        type=str,
        default=str(FRAMES_DIR),
        help="Directorio base de frames originales (por defecto NTHU_DDD/frames).",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="",
        help=(
            "Directorio de salida para los frames degradados. "
            "Si se deja vacío, se crea automáticamente como frames_qXXX junto a frames-dir."
        ),
    )

    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--all",
        action="store_true",
        help="Procesa todas las carpetas de frames detectadas en frames-dir.",
    )
    g.add_argument(
        "--video",
        type=str,
        help=(
            "Nombre de carpeta/stem a procesar (por ejemplo '001_glasses_yawning'). "
            "Se buscan coincidencias bajo frames-dir."
        ),
    )

    ap.add_argument(
        "--scale",
        type=float,
        required=True,
        help="Factor de downsampling espacial (ej: 0.5 = mitad de resolución, 0.25 = un cuarto).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Reescribir si ya existe la carpeta de salida correspondiente al video.",
    )

    args = ap.parse_args()

    frames_root = Path(args.frames_dir).resolve()
    if not (0.0 < args.scale < 1.0):
        raise ValueError("scale debe estar en (0,1), por ejemplo 0.5 o 0.25")

    # Determinar out_root
    if args.out_dir:
        out_root = Path(args.out_dir).resolve()
    else:
        # Nombre automático: frames_qXXX, donde XXX ~ 100*scale
        suf = int(round(args.scale * 100))
        out_root = frames_root.parent / f"frames_q{suf:03d}"

    ensure_dir(out_root)

    # Selección de carpetas de frames
    if args.all:
        frame_dirs = list_frame_dirs(frames_root)
    else:
        frame_dirs = select_frame_dirs(frames_root, args.video)

    print(f"[INFO] frames_root : {frames_root}")
    print(f"[INFO] out_root    : {out_root}")
    print(f"[INFO] escala      : {args.scale:.3f}")
    print(f"[INFO] carpetas a procesar: {len(frame_dirs)}")

    total_processed = 0
    for d in frame_dirs:
        try:
            total_processed += process_one_frames_dir(
                src_dir=d,
                dst_root=out_root,
                scale=args.scale,
                overwrite=args.overwrite,
            )
        except Exception as ex:
            warnings.warn(f"[WARN] Falló carpeta {d.name}: {ex}")

    print(f"[DONE] Frames degradados totales: {total_processed}")


if __name__ == "__main__":
    main()
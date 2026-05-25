# NTHU_DDD/08_compare_with_wakeup.py
# Comparación "nativa" con WakeUp Driver (EAR + CNN de ojo + MAR->bostezo),
# ejecutando sobre frames de cada ventana del CSV de ventanas.

import argparse
from pathlib import Path
import time
import json
import cv2
import dlib
import joblib
import numpy as np
import pandas as pd
from collections import deque
from imutils import face_utils

# TensorFlow/Keras es opcional hasta que realmente lo usemos
_TF_OK = True
try:
    from tensorflow.keras.models import load_model
except Exception:
    _TF_OK = False

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()
RESULTS_DIR = resolve_path(PATHS["results"]["results_dir"])

# ---------------------------
# Carga CSV de ventanas
# ---------------------------
def load_windows(csv_path: Path, min_valid: float, min_frames: int):
    df = pd.read_csv(csv_path)
    df = df[(df["valid_ratio"] >= min_valid) & (df["n_frames"] >= min_frames)].copy()
    # etiqueta binaria (compatibilidad con tus CSVs)
    if "label_win" in df.columns:
        y = df["label_win"].astype(int).values
    else:
        y = df["lbl_drowsiness"].astype(int).values
    return df, y

# ---------------------------
# Métricas WakeUp
# ---------------------------
def eye_aspect_ratio(eye_pts):
    # eye_pts: (6,2) usando dlib 68 (ojos tienen 6 puntos cada uno)
    A = np.linalg.norm(eye_pts[1] - eye_pts[5])
    B = np.linalg.norm(eye_pts[2] - eye_pts[4])
    C = np.linalg.norm(eye_pts[0] - eye_pts[3])
    return (A + B) / (2.0 * C + 1e-8)

def mouth_aspect_ratio(mouth_pts):
    """
    Soporta:
    - mouth_pts de longitud 20 (slice [48:68] -> indexado 0..19)
    - shape completo de 68 puntos -> usamos índices 61,67, etc.
    Fórmula MAR (como en WakeUp):
      A = ||p(61)-p(67)||, B = ||p(62)-p(66)||, C = ||p(63)-p(65)||
      D = ||p(60)-p(64)||, MAR = (A+B+C)/(3*D)
    En slice 0..19, esos son: 13-19, 14-18, 15-17, 12-16.
    """
    pts = np.asarray(mouth_pts)
    n = pts.shape[0]
    if n >= 68:
        # shape completo
        p = pts
        A = np.linalg.norm(p[61] - p[67])
        B = np.linalg.norm(p[62] - p[66])
        C = np.linalg.norm(p[63] - p[65])
        D = np.linalg.norm(p[60] - p[64])
    elif n == 20:
        # slice 48..67 -> 0..19
        p = pts
        A = np.linalg.norm(p[13] - p[19])
        B = np.linalg.norm(p[14] - p[18])
        C = np.linalg.norm(p[15] - p[17])
        D = np.linalg.norm(p[12] - p[16])
    else:
        # no confiable
        return np.nan
    return (A + B + C) / (3.0 * D + 1e-8)

def calcular_puntuacion_somnolencia(microsuenos, blink_rate, yawns, pesos):
    # Receta de WakeUp
    punt = pesos['microsuenos'] * microsuenos + \
           pesos['promedio_pestaneos'] * blink_rate + \
           pesos['bostezos'] * yawns
    return float(min(max(punt, 0.0), 100.0))

# ---------------------------
# IO de modelos WakeUp
# ---------------------------
def load_wakeup_models(models_dir: Path):
    models = {}

    shp = models_dir / "shape_predictor_68_face_landmarks.dat"
    eye_h5 = models_dir / "eye_status_model.h5"
    yawn_pkl = models_dir / "modelo_bostezos_mar.pkl"
    yawn_h5 = models_dir / "modelo_bostezos_mar.h5"

    if not shp.exists():
        raise FileNotFoundError(f"Falta: {shp}")
    predictor = dlib.shape_predictor(str(shp))
    detector = dlib.get_frontal_face_detector()
    models["dlib_detector"] = detector
    models["dlib_predictor"] = predictor

    if not eye_h5.exists():
        raise FileNotFoundError(f"Falta: {eye_h5}")
    if not _TF_OK:
        raise RuntimeError("TensorFlow/Keras no disponible para cargar eye_status_model.h5")
    models["eye_cnn"] = load_model(str(eye_h5))

    if yawn_pkl.exists():
        # sklearn
        models["yawn_model_type"] = "sk"
        models["yawn_model"] = joblib.load(str(yawn_pkl))
    elif yawn_h5.exists():
        # keras
        if not _TF_OK:
            raise RuntimeError("TensorFlow/Keras no disponible para cargar modelo_bostezos_mar.h5")
        models["yawn_model_type"] = "keras"
        models["yawn_model"] = load_model(str(yawn_h5))
    else:
        # sin modelo de bostezos -> MAR umbral simple como fallback
        models["yawn_model_type"] = "none"
        models["yawn_model"] = None

    return models

def yawn_predict(models, mar_value: float) -> int:
    t = models.get("yawn_model_type", "none")
    if np.isnan(mar_value):
        return 0
    if t == "sk":
        m = models["yawn_model"]
        try:
            return int(m.predict([[mar_value]])[0])
        except Exception:
            return 0
    if t == "keras":
        m = models["yawn_model"]
        pr = m.predict(np.array([[mar_value]], dtype=np.float32), verbose=0)
        # asume softmax 2 clases
        if pr.shape[-1] == 2:
            return int(np.argmax(pr, axis=-1)[0])
        else:
            return int(pr[0] > 0.5)
    # fallback muy simple si no hay modelo
    return int(mar_value > 0.6)

# ---------------------------
# Utilidades para ROIs de ojos
# ---------------------------
def crop_eye(gray, eye_pts, pad=2):
    # rectángulo ajustado a ojo
    x_min = int(np.min(eye_pts[:, 0]))
    x_max = int(np.max(eye_pts[:, 0]))
    y_min = int(np.min(eye_pts[:, 1]))
    y_max = int(np.max(eye_pts[:, 1]))
    h, w = gray.shape[:2]
    x0 = max(0, x_min - pad)
    y0 = max(0, y_min - pad)
    x1 = min(w, x_max + pad)
    y1 = min(h, y_max + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    roi = cv2.resize(roi, (24, 24))
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=-1)  # (24,24,1)
    roi = np.expand_dims(roi, axis=0)   # (1,24,24,1)
    return roi

def eye_status(eye_roi, eye_model):
    if eye_roi is None:
        return "Unknown", 0.0
    pr = eye_model.predict(eye_roi, verbose=0)
    p_closed = float(pr.ravel()[0])
    return ("Closed" if p_closed > 0.6 else "Open"), p_closed

# ---------------------------
# Proceso por ventana
# ---------------------------
def process_window(row, frames_root: Path, models, max_frames: int | None):
    """
    row: fila del CSV de ventanas (eval)
    Devuelve: dict con métricas por ventana + latencias.
    """
    video = row["video"]
    start_f = int(row["start_frame"])
    end_f = int(row["end_frame"])
    fps = float(row.get("fps_used", 30.0))

    # rutas de frames (grabados por 01/02 en frames/<video>/frame_XXXX.jpg)
    vdir = frames_root / str(video)
    if not vdir.exists():
        return None

    # lista de frames a muestrear dentro de la ventana
    ids = list(range(start_f, end_f + 1))
    if max_frames and max_frames > 0 and len(ids) > max_frames:
        # muestreo uniforme para acotar cómputo
        idxs = np.linspace(0, len(ids) - 1, max_frames).astype(int)
        ids = [ids[i] for i in idxs]

    det = models["dlib_detector"]
    pred = models["dlib_predictor"]
    eye_model = models["eye_cnn"]

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]   # 42..48
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]  # 36..42
    (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]      # 48..68

    # Acumuladores tipo WakeUp:
    blink_counter = 0
    microsleep_detected = False
    microsuenos_acum = 0
    microsuenos_acum_1 = 0
    blink_timestamps = deque()
    yawn_timestamps = deque()
    total_blinks = 0
    total_yawns = 0

    microsleep_start_time = None
    mouth_open_start_time = None
    start_t = time.time()

    for f_id in ids:
        fpath = vdir / f"frame_{f_id:06d}.jpg"
        img = cv2.imread(str(fpath))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        rects = det(gray, 0)
        if len(rects) == 0:
            continue

        # usar la primera cara detectada (consistente con WakeUp original)
        shape = pred(gray, rects[0])
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]  # slice 20x2

        # EAR
        ear_left = eye_aspect_ratio(leftEye)
        ear_right = eye_aspect_ratio(rightEye)

        # CNN ojos
        left_roi = crop_eye(gray, leftEye)
        right_roi = crop_eye(gray, rightEye)
        l_status, _ = eye_status(left_roi, eye_model)
        r_status, _ = eye_status(right_roi, eye_model)

        # lógica microsueño (WakeUp usa threshold 0.7 s con ambos ojos cerrados)
        now = time.time()
        microsleep_thr = 0.7
        if l_status == "Closed" and r_status == "Closed":
            if microsleep_start_time is None:
                microsleep_start_time = now
            blink_counter += 1
            if now - microsleep_start_time >= microsleep_thr:
                microsuenos_acum_1 += 1
                if not microsleep_detected:
                    microsuenos_acum += 1
                    microsleep_detected = True
        else:
            if blink_counter > 1 and not microsleep_detected:
                total_blinks += 1
                blink_timestamps.append(now)
            blink_counter = 0
            microsleep_start_time = None
            microsleep_detected = False

        # MAR / bostezos
        mar = mouth_aspect_ratio(mouth)
        yawn_flag = yawn_predict(models, mar)

        if yawn_flag:
            if mouth_open_start_time is None:
                mouth_open_start_time = now
            elif (now - mouth_open_start_time) >= 4.0:
                total_yawns += 1
                yawn_timestamps.append(now)
                mouth_open_start_time = None
        else:
            mouth_open_start_time = None

        # Deslizar ventanas de 60s (tiempo real sería con timestamps de captura;
        # aquí aproximamos usando fps y número de frames, pero mantenemos deque para consistencia)
        while blink_timestamps and now - blink_timestamps[0] > 60:
            blink_timestamps.popleft()
        while yawn_timestamps and now - yawn_timestamps[0] > 60:
            yawn_timestamps.popleft()

    elapsed = time.time() - start_t
    frames_proc = len(ids)
    proc_fps = frames_proc / elapsed if elapsed > 0 else 0.0

    # tasas/min en ventana (aprox con deques ya “limpios”)
    blink_rate_60s = float(len(blink_timestamps))
    yawn_rate_60s = float(len(yawn_timestamps))

    pesos = {'microsuenos': 7.0, 'promedio_pestaneos': 0.3, 'bostezos': 2.0}
    score = calcular_puntuacion_somnolencia(microsuenos_acum_1, blink_rate_60s, total_yawns, pesos)

    return {
        "video": video,
        "win_id": int(row["win_id"]),
        "start_sec": float(row["start_sec"]),
        "end_sec": float(row["end_sec"]),
        "y_true": int(row["label_win"] if "label_win" in row.index else row["lbl_drowsiness"]),
        "score": score,  # 0..100
        "microsleeps": int(microsuenos_acum),
        "microsleeps_1": int(microsuenos_acum_1),
        "total_blinks": int(total_blinks),
        "total_yawns": int(total_yawns),
        "blink_rate_60s": blink_rate_60s,
        "yawn_rate_60s": yawn_rate_60s,
        "proc_fps": proc_fps,
        "frames_used": frames_proc
    }

# ---------------------------
# MAIN
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native"], default="native")
    ap.add_argument("--windows", required=True, help="CSV de ventanas (03)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--frames-root", required=True, help="Carpeta con frames/<video>/frame_*.jpg")
    ap.add_argument("--models-dir", required=True, help="Carpeta con shape_predictor_68..., eye_status_model.h5, modelo_bostezos...")
    ap.add_argument("--benchmark-frames", type=int, default=0, help="Máximo de frames por ventana (0 = todos)")
    args = ap.parse_args()

    csv_path = Path(args.windows)
    frames_root = Path(args.frames_root)
    models_dir = Path(args.models_dir)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_all, y_all = load_windows(csv_path, args.min_valid, args.min_frames)
    # trabajemos sobre split eval (la comparación más justa para métricas)
    df_eval = df_all[df_all["dataset_split"] == "eval"].copy()
    print(f"[INFO] Ventanas (eval): {len(df_eval)}")

    models = load_wakeup_models(models_dir)

    rows = []
    for _, row in df_eval.iterrows():
        out = process_window(row, frames_root, models, max_frames=args.benchmark_frames)
        if out is not None:
            rows.append(out)

    if not rows:
        print("[WARN] No se generaron resultados.")
        return

    df_pred = pd.DataFrame(rows)
    # Normaliza score 0..100 a 0..1 para AUC
    try:
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
        score01 = (df_pred["score"].values / 100.0).clip(0, 1)
        y_true = df_pred["y_true"].values.astype(int)
        # decisión simple: score>=50 como positivo
        y_pred = (score01 >= 0.5).astype(int)
        met = {
            "acc": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "prec": float(precision_score(y_true, y_pred, zero_division=0)),
            "rec": float(recall_score(y_true, y_pred, zero_division=0)),
        }
        try:
            met["auc"] = float(roc_auc_score(y_true, score01))
        except Exception:
            met["auc"] = np.nan
        lat_mean = float(df_pred["frames_used"].sum() / max(1.0, df_pred["proc_fps"].sum()))
        lat_med = float(np.median((df_pred["frames_used"] / (df_pred["proc_fps"] + 1e-8)).values))
    except Exception:
        met = {"acc": np.nan, "f1": np.nan, "prec": np.nan, "rec": np.nan, "auc": np.nan}
        lat_mean = np.nan
        lat_med = np.nan

    # Guardar
    pred_path = RESULTS_DIR / f"wakeup_predictions_{args.tag}.csv"
    sum_path  = RESULTS_DIR / f"wakeup_summary_{args.tag}.csv"

    df_pred_out = df_pred.copy()
    df_pred_out.insert(0, "tag", args.tag)
    df_pred_out.to_csv(pred_path, index=False)
    print(f"[SAVE] {pred_path}")

    df_sum = pd.DataFrame([{
        "tag": args.tag,
        **met,
        "latency_sec_mean": lat_mean,
        "latency_sec_median": lat_med,
        "benchmark_frames": int(args.benchmark_frames)
    }])
    df_sum.to_csv(sum_path, index=False)
    print(f"[SAVE] {sum_path}")
    print("[DONE] Comparación WakeUp (modo nativo).")

if __name__ == "__main__":
    main()
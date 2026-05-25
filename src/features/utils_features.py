"""
utils_features.py (alineado con 02_landmarks_features.py)

Proporciona:
- FaceTracker: wrapper de MediaPipe Face Mesh para extraer landmarks 468+ (refine_landmarks=True)
- compute_ear: Eye Aspect Ratio (ojo izquierdo y derecho, promedio)
- compute_mar: Mouth Aspect Ratio (apertura/anchura)
- compute_head_pose_degrees: estimación ligera de pitch/yaw/roll sin intrínsecos (aprox.)
- eyelid_curvature_sobel_ext: curvatura de párpado superior (|a| de ajuste cuadrático) con Sobel

Notas:
- Los índices de landmarks corresponden a MediaPipe Face Mesh (468 puntos + refinados).
- Para robustez, todas las funciones devuelven floats; si no se puede calcular, devuelven np.nan.
"""

import numpy as np
import cv2

try:
    import mediapipe as mp
    _MP_OK = True
except Exception:
    _MP_OK = False

# -------------------------
# FaceTracker
# -------------------------
class FaceTracker:
    def __init__(self, confidence: float = 0.5, static_image_mode: bool = False):
        if not _MP_OK:
            raise ImportError("mediapipe no está instalado. Instálalo con: pip install mediapipe==0.10.14")
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=True,               # iris y contornos de ojos/boca refinados
            min_detection_confidence=confidence,
            min_tracking_confidence=confidence,
        )

    def get_landmarks(self, bgr_image):
        """
        Devuelve (ok, landmarks_xy, conf)
        - landmarks_xy: np.ndarray [N, 2] en coordenadas de píxel (x, y)
        - conf: 1.0 si hay rostro, 0.0 si no
        """
        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return False, None, 0.0
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)  # (N,2)
        return True, pts, 1.0


# -------------------------
# Utilidades geométricas
# -------------------------
def _dist(a, b):
    return float(np.linalg.norm(a - b))

def _angle_deg(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


# -------------------------
# EAR (Eye Aspect Ratio) con MediaPipe
# -------------------------
_L_EYE = dict(p1=33,  p4=133, p2=160, p6=144, p3=158, p5=153)
_R_EYE = dict(p1=263, p4=362, p2=385, p6=380, p3=387, p5=373)

def _ear_from_indices(pts, idxs):
    try:
        p1, p2, p3, p4, p5, p6 = [pts[idxs[k]] for k in ("p1", "p2", "p3", "p4", "p5", "p6")]
        ear = (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4) + 1e-6)
        return float(ear)
    except Exception:
        return np.nan

def compute_ear(landmarks_xy: np.ndarray):
    if landmarks_xy is None or len(landmarks_xy) < 400:
        return np.nan
    le = _ear_from_indices(landmarks_xy, _L_EYE)
    re = _ear_from_indices(landmarks_xy, _R_EYE)
    if np.isnan(le) and np.isnan(re):
        return np.nan
    if np.isnan(le): return re
    if np.isnan(re): return le
    return (le + re) / 2.0


# -------------------------
# MAR (Mouth Aspect Ratio)
# -------------------------
# Puntos de MediaPipe mapeados a la notación P1..P8 de la fórmula de MAR
_MOUTH = dict(
    p1=78,   # comisura izquierda
    p2=81,   # punto superior-izq
    p3=13,   # punto superior-centro
    p4=311,  # punto superior-der
    p5=308,  # comisura derecha
    p6=402,  # punto inferior-der
    p7=14,   # punto inferior-centro
    p8=178   # punto inferior-izq
)

def compute_mar(landmarks_xy: np.ndarray):
    try:
        # Extraer los 8 puntos
        p1 = landmarks_xy[_MOUTH["p1"]]
        p2 = landmarks_xy[_MOUTH["p2"]]
        p3 = landmarks_xy[_MOUTH["p3"]]
        p4 = landmarks_xy[_MOUTH["p4"]]
        p5 = landmarks_xy[_MOUTH["p5"]]
        p6 = landmarks_xy[_MOUTH["p6"]]
        p7 = landmarks_xy[_MOUTH["p7"]]
        p8 = landmarks_xy[_MOUTH["p8"]]

        # Numerador: tres distancias verticales
        num = (
            _dist(p2, p8) +
            _dist(p3, p7) +
            _dist(p4, p6)
        )

        # Denominador: 3 * distancia horizontal entre comisuras
        den = 3.0 * _dist(p5, p1) + 1e-6

        mar = num / den
        return float(mar)
    except Exception:
        return np.nan

# -------------------------
# Pose estimada (ligera)
# -------------------------
def compute_head_pose_degrees(landmarks_xy: np.ndarray):
    try:
        left_eye_outer  = landmarks_xy[33]
        right_eye_outer = landmarks_xy[263]
        nose_tip        = landmarks_xy[1]
        chin            = landmarks_xy[152]
        brow_L          = landmarks_xy[105]
        brow_R          = landmarks_xy[334]

        # roll
        vec = right_eye_outer - left_eye_outer
        roll = _angle_deg(vec)

        # yaw
        eye_mid = (left_eye_outer + right_eye_outer) / 2.0
        eye_dist = _dist(left_eye_outer, right_eye_outer) + 1e-6
        yaw = 30.0 * float((nose_tip[0] - eye_mid[0]) / eye_dist)  # escala heurística

        # pitch
        brow_mid = (brow_L + brow_R) / 2.0
        face_h = _dist(brow_mid, chin) + 1e-6
        pitch = -40.0 * float((nose_tip[1] - brow_mid[1]) / face_h)

        return float(pitch), float(yaw), float(roll)
    except Exception:
        return np.nan, np.nan, np.nan


# -------------------------
# Curvatura de párpado superior (Sobel + ajuste cuadrático)
# -------------------------
def eyelid_curvature_sobel_ext(bgr_image, landmarks_xy: np.ndarray):
    try:
        if landmarks_xy is None or len(landmarks_xy) < 300:
            return np.nan
        p_outer = landmarks_xy[33]
        p_inner = landmarks_xy[133]
        cx, cy = (p_outer + p_inner) / 2.0
        eye_w = _dist(p_outer, p_inner)
        eye_h = eye_w * 0.6
        pad = eye_w * 0.5

        x1 = max(int(cx - eye_w/2 - pad), 0)
        x2 = min(int(cx + eye_w/2 + pad), bgr_image.shape[1]-1)
        y1 = max(int(cy - eye_h/2 - pad), 0)
        y2 = min(int(cy + eye_h/2 + pad), bgr_image.shape[0]-1)
        if x2 <= x1 or y2 <= y1:
            return np.nan

        roi = bgr_image[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        sobel = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel = cv2.convertScaleAbs(sobel)
        thr = max(10, int(np.mean(sobel) + np.std(sobel)))
        _, bw = cv2.threshold(sobel, thr, 255, cv2.THRESH_BINARY)

        ys, xs = np.where(bw > 0)
        if len(xs) < 20:
            return np.nan
        curve_pts = []
        for col in np.unique(xs):
            ys_col = ys[xs == col]
            y_top = ys_col.min()
            curve_pts.append([col, y_top])
        curve_pts = np.array(curve_pts, dtype=np.float32)

        X = np.vstack([curve_pts[:,0]**2, curve_pts[:,0], np.ones_like(curve_pts[:,0])]).T
        y = curve_pts[:,1]
        try:
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            a = float(coef[0])
            return abs(a)
        except np.linalg.LinAlgError:
            return np.nan
    except Exception:
        return np.nan
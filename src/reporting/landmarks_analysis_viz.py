# 12_landmark_analysis_viz.py
# Muestra:
#  (a) Tabla simple con métricas NN por tag (nn_metrics_*.csv)
#  (b) Visualización de landmarks más importantes (nn_landmark_importance_*.csv)
#  (c) Visualización de clusters principales (nn_landmark_clusters_*.csv)
#     superpuestos sobre un rostro de ejemplo tomado de NTHU_DDD/features/landmarks/<video>.npz
#
# Ahora también:
#  (d) Visualizaciones análogas para el método f(x+eps), cuyos CSV terminan
#      con _fxeps (por ejemplo: nn_landmark_importance_{tag}_fxeps.csv).
#
# Salidas: NTHU_DDD/results/report/landmarks/*
#   - nn_metrics_all.csv
#   - nn_topK_landmarks_{tag}.png
#   - nn_top_clusters_{tag}.png
#   - nn_topK_landmarks_{tag}_fxeps.png   (si existen CSV fxeps)
#   - nn_top_clusters_{tag}_fxeps.png     (si existen clusters fxeps)

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

FEAT_DIR = resolve_path(
    PATHS["data"]["features_dir"]
)

LAND_DIR = resolve_path(
    PATHS["data"]["landmarks_dir"]
)

NN_DIR = resolve_path(
    PATHS["results"]["results_dir"]
) / "nn_landmarks"

OUT_DIR = resolve_path(
    PATHS["results"]["landmarks_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TAGS = ["win2_hop1", "win3_hop1", "win4_hop2", "win6_hop3", "win8_hop4"]

def load_first_face_xy():
    """Carga un (468,2) de ejemplo desde el primer .npz disponible."""
    npzs = sorted(LAND_DIR.glob("*.npz"))
    if not npzs:
        print("[WARN] No hay .npz en", LAND_DIR)
        return None
    data = np.load(npzs[0], allow_pickle=True)
    LM = data["landmarks_xy"]  # (F, 468, 2)
    conf = data["conf"] if "conf" in data.files else None
    if conf is not None and len(conf) == len(LM):
        idx = int(np.nanargmax(conf))
    else:
        idx = LM.shape[0] // 2
    xy = LM[idx].astype(float)  # (468,2)
    # Normalizamos a [0,1] para dibujar consistente
    xs = xy[:, 0]; ys = xy[:, 1]
    x_min, x_max = np.nanmin(xs), np.nanmax(xs)
    y_min, y_max = np.nanmin(ys), np.nanmax(ys)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    xs = (xs - x_min) / (x_max - x_min)
    ys = (ys - y_min) / (y_max - y_min)
    return np.stack([xs, ys], axis=1)

def draw_landmarks_base(ax, xy, alpha_all=0.2):
    ax.scatter(xy[:,0], 1.0-xy[:,1], s=12, alpha=alpha_all, edgecolor="none")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("Rostro de ejemplo (468 puntos)")

def find_importance_file(tag: str, method_suffix: str | None = None) -> Path | None:
    """
    Busca el CSV de importancia para un tag y método.
    method_suffix:
      - None  -> archivo "base" (permutación): nn_landmark_importance_{tag}.csv
      - "fxeps" -> buscar archivos que terminen en _fxeps para ese tag.
    """
    if method_suffix is None:
        p = NN_DIR / f"nn_landmark_importance_{tag}.csv"
        return p if p.exists() else None

    # Para fxeps: intentar algunos nombres comunes y luego un glob robusto
    candidates = [
        NN_DIR / f"nn_landmark_importance_{tag}_{method_suffix}.csv",
        NN_DIR / f"nn_landmark_importance_{method_suffix}_{tag}.csv",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Fallback: cualquier archivo que contenga tag y method_suffix en el nombre
    globs = list(NN_DIR.glob(f"nn_landmark_importance*{tag}*{method_suffix}*.csv"))
    if globs:
        return globs[0]
    return None

def find_clusters_file(tag: str, method_suffix: str | None = None) -> Path | None:
    """
    Análogo a find_importance_file pero para clusters.
    """
    if method_suffix is None:
        p = NN_DIR / f"nn_landmark_clusters_{tag}.csv"
        return p if p.exists() else None

    candidates = [
        NN_DIR / f"nn_landmark_clusters_{tag}_{method_suffix}.csv",
        NN_DIR / f"nn_landmark_clusters_{method_suffix}_{tag}.csv",
    ]
    for c in candidates:
        if c.exists():
            return c

    globs = list(NN_DIR.glob(f"nn_landmark_clusters*{tag}*{method_suffix}*.csv"))
    if globs:
        return globs[0]
    return None

def plot_top_landmarks_from_file(imp_path: Path, xy, tag: str, K: int = 25,
                                 method_suffix: str | None = None):
    """
    Dibuja los K landmarks más importantes desde un archivo de importancias.
    method_suffix se usa para ajustar el título y el nombre del PNG.
    """
    if imp_path is None or not imp_path.exists():
        return
    df = pd.read_csv(imp_path)
    if df.empty:
        return
    # Espera columnas: feat_idx, importance
    df = df.sort_values("importance", ascending=False).head(K)
    idxs = df["feat_idx"].astype(int).values

    plt.figure(figsize=(5,5))
    ax = plt.gca()
    draw_landmarks_base(ax, xy, alpha_all=0.15)
    ax.scatter(xy[idxs,0], 1.0-xy[idxs,1], s=40, marker="o")
    for i in idxs:
        ax.text(xy[i,0], 1.0-xy[i,1], str(i), fontsize=6)

    if method_suffix is None:
        title = f"Landmarks de mayor importancia — {tag} (perm)"
        suffix = ""
    else:
        title = f"Landmarks de mayor importancia — {tag} ({method_suffix})"
        suffix = f"_{method_suffix}"
    ax.set_title(title)
    outp = OUT_DIR / f"nn_topK_landmarks_{tag}{suffix}.png"
    plt.tight_layout()
    plt.savefig(outp, dpi=150)
    plt.close()
    print("[SAVE]", outp)

def plot_top_clusters_from_file(clus_path: Path, xy, tag: str, top_n: int = 3,
                                method_suffix: str | None = None):
    """
    Dibuja los clusters principales desde un archivo de clusters.
    """
    if clus_path is None or not clus_path.exists():
        return
    df = pd.read_csv(clus_path)
    if df.empty:
        return
    df = df.sort_values("size", ascending=False).head(top_n)

    if method_suffix is None:
        suffix = ""
    else:
        suffix = f"_{method_suffix}"

    plt.figure(figsize=(5*top_n, 5))
    for j, (_, row) in enumerate(df.iterrows(), start=1):
        ax = plt.subplot(1, top_n, j)
        draw_landmarks_base(ax, xy, alpha_all=0.08)
        members = [int(x) for x in str(row["members"]).split()]
        ax.scatter(xy[members,0], 1.0-xy[members,1], s=40, marker="o")
        title = f"Cluster {int(row['cluster_id'])} (size={int(row['size'])})"
        if method_suffix is not None:
            title += f" [{method_suffix}]"
        ax.set_title(title)
        for i in members:
            ax.text(xy[i,0], 1.0-xy[i,1], str(i), fontsize=6)

    outp = OUT_DIR / f"nn_top_clusters_{tag}{suffix}.png"
    plt.tight_layout()
    plt.savefig(outp, dpi=150)
    plt.close()
    print("[SAVE]", outp)

def main():
    # Tabla simple de métricas NN por tag (se mantiene igual)
    rows = []
    for tag in TAGS:
        p = NN_DIR / f"nn_metrics_{tag}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["tag"] = tag
            rows.append(df)
    if rows:
        allm = pd.concat(rows, ignore_index=True)
        outp = OUT_DIR / "nn_metrics_all.csv"
        allm.to_csv(outp, index=False)
        print("[SAVE]", outp)
    else:
        print("[WARN] No se encontraron nn_metrics_*.csv")

    # Visualizaciones (perm + fxeps)
    xy = load_first_face_xy()
    if xy is None:
        print("[WARN] No se puede dibujar sin landmarks de ejemplo.")
        return

    for tag in TAGS:
        # --- Método base (permutación / 07c) ---
        imp_perm = find_importance_file(tag, method_suffix=None)
        clus_perm = find_clusters_file(tag, method_suffix=None)
        if imp_perm is not None:
            plot_top_landmarks_from_file(imp_perm, xy, tag, K=25, method_suffix=None)
        if clus_perm is not None:
            plot_top_clusters_from_file(clus_perm, xy, tag, top_n=3, method_suffix=None)

        # --- Método f(x+eps) / 07d (archivos terminan en _fxeps) ---
        imp_fx = find_importance_file(tag, method_suffix="fxeps")
        if imp_fx is not None:
            plot_top_landmarks_from_file(imp_fx, xy, tag, K=25, method_suffix="fxeps")

        clus_fx = find_clusters_file(tag, method_suffix="fxeps")
        if clus_fx is not None:
            plot_top_clusters_from_file(clus_fx, xy, tag, top_n=3, method_suffix="fxeps")

    print("[DONE] 12_landmark_analysis_viz listo (perm + fxeps).")

if __name__ == "__main__":
    main()
# 15_compare_quality_05.py
# Comparación de trade-off F1 vs Latencia de 05_runtime_eval para calidades
# 100%, 50% y 25% usando la ventana/salto win4_hop2.
#
# Lee:
#   - results/runtime_eval/runtime_summary_win4_hop2.csv
#   - results/runtime_eval/runtime_summary_win4_hop2_q050.csv
#   - results/runtime_eval/runtime_summary_win4_hop2_q025.csv
#
# Genera un gráfico por modelo (ann, cnn, rf, svm):
#   - X: latency_sec_mean
#   - Y: f1
#   - Color: feature_set (core set / combinaciones)
#   - Marcador: calidad (100%, 50%, 25%)
#
# Salidas:
#   NTHU_DDD/results/report/quality/05_tradeoff_f1_vs_latency_<model>_win4_hop2.png

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

RUNTIME_DIR = resolve_path(
    PATHS["results"]["results_dir"]
) / "runtime_eval"

OUT_DIR = resolve_path(
    PATHS["results"]["quality_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Archivos de entrada
FILES = {
    "q100": RUNTIME_DIR / "runtime_summary_win4_hop2.csv",
    "q050": RUNTIME_DIR / "runtime_summary_win4_hop2_q050.csv",
    "q025": RUNTIME_DIR / "runtime_summary_win4_hop2_q025.csv",
}

QUALITY_LABELS = {
    "q100": "100% (original)",
    "q050": "50%",
    "q025": "25%",
}

QUALITY_MARKERS = {
    "q100": "o",   # círculo
    "q050": "s",   # cuadrado
    "q025": "^",   # triángulo
}

# Orden de core sets / combinaciones (mismos que vienes usando)
FEATURE_SET_ORDER = [
    "ojos",
    "boca",
    "pose",
    "curvatura",
    "ojos+boca",
    "ojos+pose",
    "ojos+curvatura",
    "boca+pose",
    "ojos+boca+pose",
    "ojos+boca+curvatura",
    "boca+pose+curvatura",
    "ojos+pose+curvatura",
    "core set completo"
]

def load_runtime_with_quality():
    """
    Carga los CSV de runtime_summary_win4_hop2* y añade 'quality'
    para identificar 100%, 50% y 25%.
    """
    dfs = []
    for q, path in FILES.items():
        if not path.exists():
            print(f"[WARN] No se encontró {path}, se omite '{q}'.")
            continue
        df = pd.read_csv(path)
        df["quality"] = q
        # modelos en minúsculas para filtrar robusto
        df["model"] = df["model"].astype(str).str.lower()
        df["feature_set"] = df["feature_set"].astype(str)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def filter_core_sets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra:
      - Solo scenario == 'ALL'
      - Excluye feature_set que empiecen con 'single::'
      - Solo feature_sets definidos en FEATURE_SET_ORDER
    """
    if df.empty:
        return df
    sub = df.copy()
    sub = sub[sub["scenario"] == "ALL"]
    sub = sub[~sub["feature_set"].str.startswith("single::")]
    sub = sub[sub["feature_set"].isin(FEATURE_SET_ORDER)]
    return sub

def plot_tradeoff_for_model(df_all: pd.DataFrame, model_name: str):
    """
    Genera gráfico F1 vs latency_sec_mean para un modelo dado (ann, cnn, rf, svm):
      - Un punto por (feature_set, quality)
      - Color: feature_set
      - Marcador: quality
    """
    df = df_all[df_all["model"] == model_name].copy()
    if df.empty:
        print(f"[WARN] No hay datos para el modelo '{model_name}'.")
        return

    df = filter_core_sets(df)
    if df.empty:
        print(f"[WARN] Sin core sets válidos para '{model_name}'.")
        return

    # Agregar por (feature_set, quality) por si hay múltiples filas
    agg = (df.groupby(["feature_set", "quality"], as_index=False)
             .agg(
                 f1=("f1", "mean"),
                 latency_sec_mean=("latency_sec_mean", "mean")
             ))

    if agg.empty:
        print(f"[WARN] Aggregado vacío para '{model_name}'.")
        return

    # Lista de feature_sets presentes y ordenados
    feat_sets = sorted(agg["feature_set"].unique(), key=lambda fs: FEATURE_SET_ORDER.index(fs) if fs in FEATURE_SET_ORDER else 999)

    # Asignamos colores a cada feature_set usando una paleta amplia (tab20)
    cmap = plt.cm.get_cmap("tab20", len(feat_sets))
    color_map = {fs: cmap(i) for i, fs in enumerate(feat_sets)}

    plt.figure(figsize=(8, 6))

    # Graficar puntos
    for _, row in agg.iterrows():
        fs = row["feature_set"]
        q = row["quality"]
        x = row["latency_sec_mean"]
        y = row["f1"]
        plt.scatter(
            x, y,
            color=color_map[fs],
            marker=QUALITY_MARKERS.get(q, "o"),
            s=70,
            edgecolor="k",
            linewidth=0.5,
            alpha=0.9
        )

    plt.xlabel("Latencia promedio (segundos)")
    plt.ylabel("F1-score")
    plt.grid(True, linestyle="--", alpha=0.3)

    # Título
    plt.title(f"Trade-off F1 vs Latencia por agrupación de features — {model_name}")

    # Leyenda 1: colores = feature_set
    feature_handles = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=color_map[fs], markeredgecolor='k', markersize=8,
               label=fs)
        for fs in feat_sets
    ]

    # Leyenda 2: marcadores = calidad
    quality_handles = [
        Line2D([0], [0],
               marker=QUALITY_MARKERS[q],
               color='k',
               linestyle='',
               markersize=8,
               label=QUALITY_LABELS.get(q, q))
        for q in ["q100", "q050", "q025"] if q in agg["quality"].unique()
    ]

    # Colocamos dos leyendas: una para feature_set, otra para calidad
    first_legend = plt.legend(
        handles=feature_handles,
        title="Core set / combinación",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.,
        fontsize=8
    )
    plt.gca().add_artist(first_legend)

    plt.legend(
        handles=quality_handles,
        title="Calidad de video",
        bbox_to_anchor=(1.02, 0),
        loc="lower left",
        borderaxespad=0.,
        fontsize=8
    )

    plt.tight_layout()

    out_name = OUT_DIR / f"05_tradeoff_f1_vs_latency_{model_name}_win4_hop2.png"
    plt.savefig(out_name, dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVE]", out_name)

def main():
    df_all = load_runtime_with_quality()
    if df_all.empty:
        print("[ERR] No se pudieron cargar runtime_summary_win4_hop2*.")
        return

    models = ["ann", "cnn", "rf", "svm"]
    for m in models:
        plot_tradeoff_for_model(df_all, m)

    print("[DONE] Comparación F1 vs Latencia (05) para calidades 100/50/25.")

if __name__ == "__main__":
    main()
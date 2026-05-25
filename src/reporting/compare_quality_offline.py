# 14_compare_quality_04.py
# Comparación de rendimientos F1 de 04_train_eval para calidad 100%, 50% y 25%
# usando la ventana/salto win4_hop2.
#
# Lee:
#   - results/metrics_overall_win4_hop2.csv
#   - results/metrics_overall_win4_hop2_q050.csv
#   - results/metrics_overall_win4_hop2_q025.csv
#
# Salidas (una figura por modelo):
#   NTHU_DDD/results/report/quality/04_f1_by_feature_set_<model>_win4_hop2.png

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

RES_DIR = resolve_path(
    PATHS["results"]["results_dir"]
)

OUT_DIR = resolve_path(
    PATHS["results"]["quality_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Archivos de entrada
FILES = {
    "q100": RES_DIR / "metrics_overall_win4_hop2.csv",
    "q050": RES_DIR / "metrics_overall_win4_hop2_q050.csv",
    "q025": RES_DIR / "metrics_overall_win4_hop2_q025.csv",
}

# Etiquetas amigables para la leyenda
QUALITY_LABELS = {
    "q100": "100% (original)",
    "q050": "50%",
    "q025": "25%",
}

# Orden de core sets / combinaciones a mostrar en el eje X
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

def load_metrics_with_quality():
    """
    Carga los tres CSV de metrics_overall_win4_hop2* y añade una columna 'quality'
    para identificar 100%, 50% y 25%.
    """
    dfs = []
    for q, path in FILES.items():
        if not path.exists():
            print(f"[WARN] No se encontró {path}, se omite '{q}'.")
            continue
        df = pd.read_csv(path)
        df["quality"] = q
        # Normalizamos modelo en minúsculas para filtrar de forma robusta
        df["model"] = df["model"].astype(str).str.lower()
        df["feature_set"] = df["feature_set"].astype(str)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def plot_f1_by_feature_set(df_all: pd.DataFrame, model_name: str):
    """
    Genera un gráfico para un modelo dado (ann, cnn, rf, svm):
    - X: feature_set (core sets y combinaciones)
    - 3 barras por feature_set: q100, q050, q025
    - Y: F1-score
    """
    # Filtrar por modelo
    df = df_all[df_all["model"] == model_name].copy()
    if df.empty:
        print(f"[WARN] No hay datos para el modelo '{model_name}'.")
        return

    # Asegurarse de que existe F1
    if "f1" not in df.columns:
        print(f"[ERR] La columna 'f1' no existe en los metrics_overall para '{model_name}'.")
        return

    # Nos quedamos solo con las feature_set que estén en FEATURE_SET_ORDER
    df = df[df["feature_set"].isin(FEATURE_SET_ORDER)].copy()
    if df.empty:
        print(f"[WARN] No hay feature_set reconocidos para '{model_name}'.")
        return

    # Determinar feature_sets presentes en las tres calidades (para tener siempre 3 barras por grupo)
    present_by_q = {
        q: set(df[df["quality"] == q]["feature_set"].unique())
        for q in df["quality"].unique()
    }
    # Intersección de todas las calidades disponibles
    common_features = set(FEATURE_SET_ORDER)
    for s in present_by_q.values():
        common_features &= s

    if not common_features:
        print(f"[WARN] No hay feature_set comunes entre calidades para '{model_name}'.")
        return

    # Orden final de feature_sets (según FEATURE_SET_ORDER)
    feat_order = [fs for fs in FEATURE_SET_ORDER if fs in common_features]

    # Agregamos por (feature_set, quality) por si hay más de una fila
    agg = (df[df["feature_set"].isin(feat_order)]
             .groupby(["feature_set", "quality"], as_index=False)
             .agg(f1=("f1", "mean")))

    # Preparar figure
    x = np.arange(len(feat_order))
    qualities = ["q100", "q050", "q025"]
    # Solo incluimos calidades que realmente existan en agg
    qualities = [q for q in qualities if q in agg["quality"].unique()]

    if not qualities:
        print(f"[WARN] No hay calidades con datos para '{model_name}'.")
        return

    n_q = len(qualities)
    bar_width = 0.8 / n_q
    offsets = (np.arange(n_q) - (n_q - 1) / 2.0) * bar_width

    plt.figure(figsize=(max(10, len(feat_order) * 0.7), 6))

    for i, q in enumerate(qualities):
        sub = agg[agg["quality"] == q].set_index("feature_set")
        # Asegurar vector alineado con feat_order
        y_vals = [sub.loc[fs, "f1"] if fs in sub.index else np.nan for fs in feat_order]
        xpos = x + offsets[i]
        plt.bar(xpos, y_vals, width=bar_width * 0.95, label=QUALITY_LABELS.get(q, q))

    plt.xticks(x, feat_order, rotation=45, ha="right")
    plt.ylabel("F1-score")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.ylim(0.0, 1.0)  # asumimos F1 en [0,1]; ajusta si usas %.
    plt.legend(title="Calidad de video")
    plt.tight_layout()

    # Título solicitado
    plt.title(f"Rendimientos F1 por agrupación de features de {model_name}")

    out_name = OUT_DIR / f"04_f1_by_feature_set_{model_name}_win4_hop2.png"
    plt.savefig(out_name, dpi=150)
    plt.close()
    print("[SAVE]", out_name)

def main():
    df_all = load_metrics_with_quality()
    if df_all.empty:
        print("[ERR] No se pudieron cargar los metrics_overall de win4_hop2.")
        return

    # Modelos a considerar (en minúsculas, como normalizamos)
    models = ["ann", "cnn", "rf", "svm"]

    for m in models:
        plot_f1_by_feature_set(df_all, m)

    print("[DONE] Comparación de F1 por feature_set (04) para calidades 100/50/25.")

if __name__ == "__main__":
    main()
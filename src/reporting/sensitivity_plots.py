# 11_sensitivity_plots_threshold.py
# Lee:
#   - sensitivity_perm_{tag}.csv
#   - sensitivity_perm_by_scenario_{tag}.csv
#   - sensitivity_fxe_{tag}.csv
#   - sensitivity_fxe_by_scenario_{tag}.csv
#
# Calcula sensibilidad promedio por (model, feature) por método
# y genera gráficos POR MODELO mostrando solo las features cuya
# importancia_media >= 0.05, para:
#   - método "perm" (permutation importance)
#   - método "fxe" (f(x + eps))
#
# Salidas: NTHU_DDD/results/report/sensitivity/*
#   - 06_sensitivity_mean_by_model_feature_perm.csv
#   - 06_sensitivity_mean_by_model_feature_fxe.csv
#   - 06_sensitivity_ge0p05_perm_<modelo>.csv / .png
#   - 06_sensitivity_ge0p05_fxe_<modelo>.csv / .png

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

SENS_DIR = resolve_path(
    PATHS["results"]["results_dir"]
) / "sensitivity"

OUT_DIR = resolve_path(
    PATHS["results"]["sensitivity_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TAGS = ["win2_hop1", "win3_hop1", "win4_hop2", "win6_hop3", "win8_hop4"]

# Umbral de importancia media
IMP_THR = -0.5

def load_concat(pattern, tags=TAGS, base=SENS_DIR):
    dfs = []
    for t in tags:
        p = base / pattern.format(tag=t)
        if p.exists():
            df = pd.read_csv(p)
            if "tag" not in df.columns:
                df.insert(0, "tag", t)
            else:
                df["tag"] = df["tag"].fillna(t)
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def save_table(df, name):
    path = OUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print("[SAVE]", path)

def plot_above_threshold(df_model, model, method_label,
                         metric_col="importance_mean", thr=IMP_THR):
    """
    Grafica, para un modelo y un método dados, las features cuya importancia_media >= thr.
    """
    if df_model.empty:
        return None

    df_f = df_model[df_model[metric_col] >= thr].copy()
    if df_f.empty:
        print(f"[INFO] Sin features >= {thr} para modelo={model}, método={method_label}")
        return None

    # Ordenar de menor a mayor para que la barra más grande quede arriba al invertir eje Y
    df_f = df_f.sort_values(metric_col, ascending=True)

    # Altura dinámica según número de features
    height = max(4, 0.3 * len(df_f))
    plt.figure(figsize=(9, height))
    plt.barh(df_f["feature"].astype(str), df_f[metric_col].values)
    plt.gca().invert_yaxis()
    plt.title(f"Sensibilidad — {model} ({method_label})")
    plt.xlabel("importancia media")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    # Si quieres grilla en ambos ejes:
    # plt.grid(axis="both", linestyle="--", alpha=0.4)

    fname = f"06_sensitivity_ge0p05_{method_label}_{model}"
    outp = OUT_DIR / f"{fname}.png"
    plt.tight_layout()
    plt.savefig(outp, dpi=150)
    plt.close()
    print("[SAVE]", outp)
    return df_f

def process_method(method_label: str, prefix: str):
    """
    method_label: "perm" o "fxe"
    prefix: parte que va en el nombre del archivo: sensitivity_<prefix>_...
    """
    # Cargar archivos de ese método (overall + by_scenario)
    s_overall  = load_concat(f"sensitivity_{prefix}" + "_{tag}.csv")
    s_by_scene = load_concat(f"sensitivity_{prefix}_by_scenario_" + "{tag}.csv")

    if s_overall.empty and s_by_scene.empty:
        print(f"[WARN] No se encontraron archivos para método '{method_label}'.")
        return

    df = pd.concat([s_overall, s_by_scene], ignore_index=True) \
         if not s_overall.empty or not s_by_scene.empty else pd.DataFrame()

    if df.empty:
        print(f"[WARN] Dataset vacío para método '{method_label}'.")
        return

    # Si existe columna 'method', filtramos por ella para asegurar consistencia
    if "method" in df.columns:
        df = df[df["method"].astype(str) == method_label]

    # Columnas esperadas
    needed = {"tag", "model", "feature", "importance_mean"}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"Faltan columnas en sensitivity ({method_label}): {missing}")

    # Promedio por (model, feature) a través de tags/escenarios
    agg = (df.groupby(["model", "feature"], as_index=False)
             .agg(importance_mean=("importance_mean", "mean"),
                  importance_std=("importance_mean", "std"),
                  n=("importance_mean", "count")))
    agg["method"] = method_label

    # Guardar tabla agregada por método
    save_table(agg, f"06_sensitivity_mean_by_model_feature_{method_label}")

    # Gráficos + tablas por modelo con threshold
    for m in agg["model"].unique():
        sub = agg[agg["model"] == m].copy()
        sel = plot_above_threshold(sub, m, method_label,
                                   metric_col="importance_mean", thr=IMP_THR)
        if sel is not None and not sel.empty:
            save_table(sel, f"06_sensitivity_ge0p05_{method_label}_{m}")

def main():
    # Método 1: permutation importance (perm)
    process_method(method_label="perm", prefix="perm")

    # Método 2: f(x + eps) (fxe)
    process_method(method_label="fxe", prefix="fxe")

    print("[DONE] 11_sensitivity_plots_threshold listo (perm + fxe, thr=0.05).")

if __name__ == "__main__":
    main()
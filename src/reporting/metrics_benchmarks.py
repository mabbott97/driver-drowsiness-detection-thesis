# 09_metrics_benchmarks.py
# Lee:
#   - metrics_overall_{tag}.csv
#   - metrics_by_single_feature_overall_{tag}.csv   (de 04_train_eval.py)
#
# En lugar de Top-5, filtra combinaciones que cumplan benchmarks:
#   acc >= 0.70, rec >= 0.85, f1 >= 0.75
#
# Genera, por cada tag (ventana/salto):
#   - CSV + gráfico de benchmarks para sets de features por modelo
#   - CSV + gráfico de benchmarks para single features por modelo
#
# Eje X: modelo
# Eje Y: F1
# Títulos: "Benchmark de rendimientos ... por ventana/salto {tag}"
# Con grilla para facilitar la comparación.

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

RES_DIR = resolve_path(PATHS["results"]["results_dir"])
OUT_DIR = resolve_path(PATHS["results"]["metrics_report_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Ajusta si quieres un subconjunto de tags
TAGS = ["win2_hop1", "win3_hop1", "win4_hop2", "win6_hop3", "win8_hop4"]

def load_concat(pattern, tags=TAGS, base=RES_DIR):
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

# -------- Filtros de benchmark --------
def filter_benchmarks_overall(metrics_overall_tag,
                              acc_min=0.70, rec_min=0.85, f1_min=0.75):
    """
    metrics_overall_tag: columnas = tag,model,feature_set,acc,f1,prec,rec,auc
    Devuelve solo filas que cumplan los benchmarks.
    """
    if metrics_overall_tag.empty:
        return metrics_overall_tag
    df = metrics_overall_tag.copy()
    df = df[(df["acc"] >= acc_min) &
            (df["rec"] >= rec_min) &
            (df["f1"]  >= f1_min)]
    return df

def filter_benchmarks_features(metrics_feature_overall_tag,
                               acc_min=0.65, rec_min=0.8, f1_min=0.70):
    """
    metrics_by_single_feature_overall_tag: columnas = tag,model,feature,acc,f1,prec,rec,auc
    Devuelve solo filas que cumplan los benchmarks.
    """
    if metrics_feature_overall_tag.empty:
        return metrics_feature_overall_tag
    df = metrics_feature_overall_tag.copy()
    df = df[(df["acc"] >= acc_min) &
            (df["rec"] >= rec_min) &
            (df["f1"]  >= f1_min)]
    return df

# -------- Orden estable de modelos en el eje X --------
def _ordered_models(df):
    if df.empty or "model" not in df.columns:
        return []
    # Preferencia: svm, rf, ann, cnn (ignorando mayúsculas/minúsculas)
    model_order_pref = ["svm", "rf", "ann", "cnn"]
    uniq = list(df["model"].astype(str).unique())
    ordered = []
    for pref in model_order_pref:
        for m in uniq:
            if m.lower() == pref and m not in ordered:
                ordered.append(m)
                break
    # Añadir modelos restantes (si hubiera nombres raros)
    for m in uniq:
        if m not in ordered:
            ordered.append(m)
    return ordered

# -------- Gráfico: eje X = modelo, eje Y = F1, color = feature/feature_set --------
def plot_benchmark_by_model(df, tag, feature_col, title, fname_png):
    """
    df: columnas ['model', feature_col, 'f1'], previamente filtrado por benchmarks.
    Agrupa por modelo en el eje X y dibuja barras desplazadas para cada feature/feature_set
    que cumpla los umbrales en ese modelo.
    """
    if df.empty:
        print(f"[INFO] Sin filas que cumplan benchmarks para {tag} ({feature_col}). No se grafica.")
        return

    df = df.copy()
    df["model"] = df["model"].astype(str)
    df[feature_col] = df[feature_col].astype(str)

    present_models = _ordered_models(df)
    if not present_models:
        return

    df = df[df["model"].isin(present_models)]

    # Número máximo de barras (features) por modelo
    counts = df.groupby("model")[feature_col].nunique()
    k_max = int(counts.max())
    if k_max <= 0:
        return

    x_pos = np.arange(len(present_models))
    bar_width = 0.8 / k_max
    offsets = (np.arange(k_max) - (k_max - 1) / 2.0) * bar_width

    # Paleta por categoría (feature/feature_set)
    cats = pd.unique(df[feature_col])
    color_map = {c: plt.cm.tab20(i % 20) for i, c in enumerate(cats)}

    plt.figure(figsize=(10, 5))

    # Para cada modelo, ordenar por F1 desc y ubicar barras
    for ix, m in enumerate(present_models):
        sub = df[df["model"] == m].sort_values("f1", ascending=False).reset_index(drop=True)
        for j in range(len(sub)):
            if j >= k_max:
                break
            row = sub.iloc[j]
            cx = x_pos[ix] + offsets[j]
            plt.bar(
                cx,
                row["f1"],
                width=bar_width * 0.95,
                color=color_map[row[feature_col]],
            )

    plt.xticks(x_pos, present_models)
    plt.ylabel("F1 score")
    plt.title(f"{title} por ventana/salto {tag}")

    # Grilla para facilitar comparación
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Leyenda: una entrada por feature/feature_set
    handles = []
    labels = []
    for c in cats:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color_map[c]))
        labels.append(c)
    plt.legend(
        handles,
        labels,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.0,
        fontsize=8,
        title=feature_col,
    )

    plt.tight_layout()
    outp = OUT_DIR / fname_png
    plt.savefig(outp, dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVE]", outp)

def main():
    # Carga conjunta de todos los tags
    mo_all = load_concat("metrics_overall_{tag}.csv")
    mf_all = load_concat("metrics_by_single_feature_overall_{tag}.csv")

    if mo_all.empty and mf_all.empty:
        print("[WARN] No se encontraron archivos de 04_train_eval.")
        return

    for tag in TAGS:
        mo = mo_all[mo_all["tag"] == tag].copy()
        mf = mf_all[mf_all["tag"] == tag].copy()

        # -------- Benchmarks por set de features (metrics_overall) --------
        if not mo.empty:
            bench_sets = filter_benchmarks_overall(mo)
            if not bench_sets.empty:
                # Guardar tabla completa de combinaciones que pasan el benchmark
                save_table(bench_sets, f"04_benchmark_by_model_feature_sets_{tag}")
                # Gráfico F1 vs modelo (color = feature_set)
                plot_benchmark_by_model(
                    bench_sets[["model", "feature_set", "f1"]],
                    tag,
                    "feature_set",
                    "Benchmark de rendimientos para sets de features distribuidos por modelos",
                    f"04_benchmark_by_model_feature_sets_{tag}.png",
                )

        # -------- Benchmarks por single feature (metrics_by_single_feature_overall) --------
        if not mf.empty:
            bench_feats = filter_benchmarks_features(mf)
            if not bench_feats.empty:
                save_table(bench_feats, f"04_benchmark_by_model_single_features_{tag}")
                plot_benchmark_by_model(
                    bench_feats[["model", "feature", "f1"]],
                    tag,
                    "feature",
                    "Benchmark de rendimientos para single features distribuidos por modelos",
                    f"04_benchmark_by_model_single_features_{tag}.png",
                )

    print("[DONE] 09_metrics_benchmarks listo.")

if __name__ == "__main__":
    main()
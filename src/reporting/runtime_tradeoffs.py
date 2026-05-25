# 10_runtime_feature_tradeoffs.py
# Analiza trade-offs de 05_runtime_eval: importancia de features y accuracy/latencia.
# Salidas: NTHU_DDD/results/report/runtime/*.csv y *.png
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============== CONFIG ==============
from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

RUNTIME_DIR = resolve_path(
    PATHS["results"]["results_dir"]
) / "runtime_eval"

OUT_DIR = resolve_path(
    PATHS["results"]["runtime_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TAGS = ["win2_hop1", "win3_hop1", "win4_hop2", "win6_hop3", "win8_hop4"]
# ====================================

def load_concat(pattern, tags=TAGS, base=RUNTIME_DIR):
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

def _filter_for_plot(df, perf_col="acc", feature_col="feature_set", drop_feature="quality", drop_k=0):
    """
    Filtra SOLO para gráficos (para no saturar la figura):
      1) excluye 'quality' (si existe) según feature_col
      2) elimina las 'drop_k' peores categorías por accuracy medio (por tag)
    """
    if df.empty:
        return df
    sub = df.copy()
    # 1) saca 'quality' si coincide exactamente con feature_col
    sub = sub[sub[feature_col].astype(str).str.lower() != str(drop_feature).lower()]
    if sub.empty:
        return sub
    # 2) saca las drop_k peores por accuracy medio (por tag)
    out_list = []
    for t, g in sub.groupby("tag"):
        means = (
            g.groupby(feature_col, as_index=False)[perf_col]
             .mean()
             .sort_values(perf_col, ascending=True)
        )
        worst = means.head(drop_k)[feature_col].tolist()
        g2 = g[~g[feature_col].isin(worst)].copy()
        out_list.append(g2)
    return pd.concat(out_list, ignore_index=True) if out_list else sub

def scatter_latency(df, title, fname, color_by="feature_set", filter_for_plot=True):
    if df.empty:
        return

    feature_col = color_by
    plot_df = _filter_for_plot(df, feature_col=feature_col) if filter_for_plot else df
    if plot_df.empty:
        print("[WARN] Nada que graficar tras el filtrado (quality + peores).", fname)
        return

    plt.figure(figsize=(8, 5))
    x = plot_df["latency_sec_mean"].values
    y = plot_df["acc"].values
    labels = plot_df[feature_col].astype(str).values

    uniq = pd.unique(labels)
    # Colormap con tantos colores distintos como categorías tengamos
    cmap = plt.cm.get_cmap("tab20", len(uniq))  # hasta 20 colores bien diferenciados

    for i, u in enumerate(uniq):
        m = labels == u
        plt.scatter(x[m], y[m], label=u, color=cmap(i))

    plt.xlabel("Latencia (s)")
    plt.ylabel("Precisión")
    plt.title(title)
    plt.grid(True, axis="both", linestyle="--", alpha=0.4)

    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left",
               borderaxespad=0., fontsize=8)
    plt.tight_layout()
    outp = OUT_DIR / f"{fname}.png"
    plt.savefig(outp, dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVE]", outp)

def main():
    # ranking_top_features_by_set
    rank = load_concat("ranking_top_features_by_set_{tag}.csv")
    if not rank.empty:
        save_table(rank, "05_rank_top_features_all")
        top_by_set = (
            rank.sort_values(["tag", "feature_set", "importance"],
                             ascending=[True, True, False])
                .groupby(["tag", "feature_set"])
                .head(10)
        )
        save_table(top_by_set, "05_rank_top_features_by_set_top10")

    # runtime_summary
    rs = load_concat("runtime_summary_{tag}.csv")
    if not rs.empty:
        save_table(rs, "05_runtime_summary_all")

        # ==========================
        # Trade-off global por feature_set (TABLA, sin filtrar)
        # ==========================
        agg = (
            rs.groupby(["tag", "feature_set"], as_index=False)
              .agg(acc=("acc", "mean"),
                   f1=("f1", "mean"),
                   auc=("auc", "mean"),
                   latency_sec_mean=("latency_sec_mean", "mean"),
                   latency_sec_median=("latency_sec_median", "mean"))
        )
        save_table(agg, "05_tradeoff_by_feature_set_mean")

        # Separar sets de features vs single features (single::<feature>)
        agg_sets = agg[~agg["feature_set"].astype(str).str.startswith("single::")].copy()
        agg_single = agg[agg["feature_set"].astype(str).str.startswith("single::")].copy()
        if not agg_single.empty:
            # extraer nombre legible del feature
            agg_single["feature"] = agg_single["feature_set"].astype(str).str.replace(r"^single::", "", regex=True)
            save_table(agg_single, "05_tradeoff_by_single_feature_mean")

        # ----- GRAF: trade-off por sets de features (filtrado visual) -----
        if not agg_sets.empty:
            scatter_latency(
                agg_sets,
                "Trade-off Precisión v/s Latencia (Feature Set)",
                "05_tradeoff_acc_vs_latency_feature_set_filtered",
                color_by="feature_set",
                filter_for_plot=True
            )

        # ----- GRAF: trade-off por single features (filtrado visual) -----
        if not agg_single.empty:
            scatter_latency(
                agg_single,
                "Trade-off Precisión vs Latencia (Single features)",
                "05_tradeoff_acc_vs_latency_single_feature_filtered",
                color_by="feature",
                filter_for_plot=True
            )

        # ==========================
        # Por escenario (TABLA, sin filtrar)
        # ==========================
        agg_s = (
            rs.groupby(["tag", "feature_set", "scenario"], as_index=False)
              .agg(acc=("acc", "mean"),
                   f1=("f1", "mean"),
                   auc=("auc", "mean"),
                   latency_sec_mean=("latency_sec_mean", "mean"))
        )
        save_table(agg_s, "05_tradeoff_by_scenario_feature_set_mean")

        # Separar sets vs single features también por escenario
        agg_s_sets = agg_s[~agg_s["feature_set"].astype(str).str.startswith("single::")].copy()
        agg_s_single = agg_s[agg_s["feature_set"].astype(str).str.startswith("single::")].copy()
        if not agg_s_single.empty:
            agg_s_single["feature"] = agg_s_single["feature_set"].astype(str).str.replace(r"^single::", "", regex=True)
            save_table(agg_s_single, "05_tradeoff_by_scenario_single_feature_mean")

        # ----- GRAF POR ESCENARIO: sets de features (filtrado visual) -----
        for sc in agg_s_sets["scenario"].unique():
            sub = agg_s_sets[agg_s_sets["scenario"] == sc]
            if sub.empty:
                continue
            scatter_latency(
                sub,
                f"Accuracy vs Latency — {sc} (sets de features, filtrado)",
                f"05_tradeoff_acc_vs_latency_{sc}_feature_set_filtered",
                color_by="feature_set",
                filter_for_plot=True
            )

        # ----- GRAF POR ESCENARIO: single features (filtrado visual) -----
        for sc in agg_s_single["scenario"].unique():
            sub = agg_s_single[agg_s_single["scenario"] == sc]
            if sub.empty:
                continue
            scatter_latency(
                sub,
                f"Accuracy vs Latency — {sc} (single features, filtrado)",
                f"05_tradeoff_acc_vs_latency_{sc}_single_feature_filtered",
                color_by="feature",
                filter_for_plot=True
            )

    print("[DONE] 10_runtime_feature_tradeoffs listo (sets + single features, con grillas).")

if __name__ == "__main__":
    main()
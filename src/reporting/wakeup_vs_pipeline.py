# 13_wakeup_vs_pipeline_rich.py
# Comparación WakeUp Driver vs nuestro pipeline usando comparison_{tag}.csv
# Salidas: NTHU_DDD/results/report/compare/*.csv y *.png

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= CONFIG ================
from src.config import load_paths_config, resolve_path

PATHS = load_paths_config()

RES_DIR = resolve_path(
    PATHS["results"]["results_dir"]
)

OUT_DIR = resolve_path(
    PATHS["results"]["compare_report_dir"]
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TAGS = ["win2_hop1", "win3_hop1", "win4_hop2", "win6_hop3", "win8_hop4"]
# ========================================

def load_comparison(tags=TAGS):
    dfs = []
    for t in tags:
        p = RES_DIR / f"comparison_{t}.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "tag" not in df.columns:
                df.insert(0, "tag", t)
            else:
                df["tag"] = df["tag"].fillna(t)
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def _best_row(df, by="f1"):
    """Devuelve la mejor fila por métrica 'by', manejando NaN. None si vacío."""
    if df.empty:
        return None
    s = df[by].astype(float)
    if s.dropna().empty:
        return None
    # usa nlargest para evitar idx label/posiciones
    best = df.loc[s.nlargest(1).index]
    return best

def select_competitors(dfc):
    """
    Selecciona para cada tag:
      - mejor WakeUp Driver por F1
      - top 5 de nuestro pipeline (por F1) agregando por (model, feature_set)
    """
    picks = []
    for t, g in dfc.groupby("tag"):
        # WakeUp Driver: intenta por nombre de pipeline
        wu = g[g["pipeline"].astype(str).str.lower().str.contains("wakeup")]
        best_wu = _best_row(wu, by="f1")
        if best_wu is not None:
            picks.append(best_wu)

        # Nuestro pipeline: agregamos por (model, feature_set) y tomamos mejor F1 de cada combo
        ours = g[~g["pipeline"].astype(str).str.lower().str.contains("wakeup")].copy()
        if not ours.empty:
            best_per_combo = []
            for (m, f), gg in ours.groupby(["model","feature_set"], dropna=False):
                br = _best_row(gg, by="f1")
                if br is not None:
                    best_per_combo.append(br)
            if best_per_combo:
                merged = pd.concat(best_per_combo, ignore_index=True)
                merged = merged.sort_values("f1", ascending=False).head(5)
                picks.append(merged)

    return pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()

def bar_auc_by_tag(df):
    if df.empty: 
        return
    # Ordena pipelines por F1 dentro de cada tag
    for t, g in df.groupby("tag"):
        plt.figure(figsize=(10,5))
        gg = g.sort_values("f1", ascending=False).copy()
        labels = gg.apply(
            lambda r: f"{r['pipeline']} • {r.get('model', '')} • {r.get('feature_set','')}",
            axis=1
        )
        plt.bar(labels, gg["f1"].values)
        plt.ylabel("F1")
        plt.title(f"WakeUp Driver vs Estudio — {t}")
        plt.xticks(rotation=45, ha="right")
        # --- Grilla en eje Y ---
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        outp = OUT_DIR / f"wakeup_vs_pipeline_f1_{t}.png"
        plt.savefig(outp, dpi=150)
        plt.close()
        print("[SAVE]", outp)

def scatter_auc_latency(df):
    if df.empty: 
        return
    for t, g in df.groupby("tag"):
        plt.figure(figsize=(8,5))
        # Colorea WakeUp vs otros
        is_wu = g["pipeline"].astype(str).str.lower().str.contains("wakeup")
        plt.scatter(
            g.loc[~is_wu, "latency_sec_mean"],
            g.loc[~is_wu, "f1"],
            label="Estudio",
            alpha=0.85
        )
        plt.scatter(
            g.loc[is_wu, "latency_sec_mean"],
            g.loc[is_wu, "f1"],
            label="WakeUp Driver",
            marker="D",
            s=70,
            alpha=0.9
        )
        plt.xlabel("Latencia (s)")
        plt.ylabel("F1")
        plt.title(f"F1 vs Latencia — {t}")
        plt.legend()
        # --- Grilla en ambos ejes ---
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        outp = OUT_DIR / f"wakeup_vs_pipeline_f1_latency_{t}.png"
        plt.savefig(outp, dpi=150)
        plt.close()
        print("[SAVE]", outp)

def main():
    dfc = load_comparison(TAGS)
    if dfc.empty:
        print("[WARN] No se encontraron comparison_{tag}.csv en", RES_DIR)
        return

    # Normaliza columnas numéricas esperadas
    for c in ["acc","f1","prec","rec","auc","latency_sec_mean","latency_sec_median"]:
        if c in dfc.columns:
            dfc[c] = pd.to_numeric(dfc[c], errors="coerce")

    dfc_sel = select_competitors(dfc.copy())
    if dfc_sel.empty:
        print("[WARN] Sin competidores seleccionados (¿falta columna 'pipeline' o métricas NaN?).")
        return

    # Guarda selección
    out_csv = OUT_DIR / "wakeup_vs_pipeline_selected.csv"
    dfc_sel.to_csv(out_csv, index=False)
    print("[SAVE]", out_csv)

    # Gráficos
    bar_auc_by_tag(dfc_sel)
    scatter_auc_latency(dfc_sel)

    print("[DONE] 13_wakeup_vs_pipeline_rich listo (con grillas).")

if __name__ == "__main__":
    main()
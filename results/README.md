# Results Directory

This directory contains the generated outputs, evaluations, visualizations, and reports obtained throughout the study.

Only lightweight final reports and visual summaries are intended to be versioned in GitHub.

Large intermediate outputs and runtime-generated files are excluded through `.gitignore`.

---

# Report Structure

## `report/metrics/`

Benchmark and performance visualizations for feature sets and single features.

Generated from:

```bash
python src/reporting/metrics_benchmarks.py
```

---

## `report/runtime/`

Runtime evaluation summaries and latency-performance trade-off analyses.

Generated from:

```bash
python src/reporting/runtime_tradeoffs.py
```

---

## `report/sensitivity/`

Sensitivity and feature importance visualizations using:

- permutation importance
- local sensitivity analysis (`f(x + eps)`)

Generated from:

```bash
python src/reporting/sensitivity_plots.py
```

---

## `report/landmarks/`

Landmark importance and cluster visualizations obtained from temporal landmark neural networks.

Generated from:

```bash
python src/reporting/landmarks_analysis_viz.py
```

---

## `report/compare/`

Comparisons between the proposed pipeline and the original WakeUp Driver pipeline.

Generated from:

```bash
python src/reporting/wakeup_vs_pipeline.py
```

---

## `report/quality/`

Image quality degradation analyses and performance trade-offs under reduced visual quality conditions.

Generated from:

```bash
python src/reporting/compare_quality_offline.py

python src/reporting/compare_quality_runtime.py
```
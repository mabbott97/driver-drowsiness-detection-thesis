# Experiments

This document describes the experimental design used to evaluate facial features, feature groups and classification models for driver drowsiness detection.

## 1. Experimental goal

The experiments aim to answer four main questions:

1. Which facial features are most useful for detecting drowsiness?
2. Do grouped feature sets outperform individual features?
3. Which model family offers the best trade-off between predictive performance and robustness?
4. How does temporal window length affect detection quality and latency?

The experiments are organized around a window-level binary classification task, where each temporal segment is labeled as drowsy or non-drowsy.

## 2. Input data

The input to the experiments is a set of window-level CSV files generated after frame extraction, landmark estimation, feature computation and temporal segmentation.

Each row corresponds to one temporal window and contains:

- video metadata;
- subject identifier;
- scenario;
- start and end frame;
- start and end time;
- window duration and hop;
- engineered facial features;
- tracking-quality indicators;
- `label_ratio`;
- `label_win`.

The expected combined input is typically:

```text
features/windows_all.csv
```

or one window file per temporal configuration.

## 3. Temporal configurations

The main experiments evaluate five window/hop settings:

| Tag | Window | Hop | Purpose |
|---|---:|---:|---|
| `win2_hop1` | 2 s | 1 s | Fastest reaction, least temporal context |
| `win3_hop1_5` | 3 s | 1.5 s | Short window with moderate context |
| `win4_hop2` | 4 s | 2 s | Reference configuration |
| `win6_hop3` | 6 s | 3 s | More stable temporal evidence |
| `win8_hop4` | 8 s | 4 s | Highest context, larger detection delay |

All configurations use 50% overlap.

## 4. Data split

All experiments preserve the subject-wise split:

| Split | Use |
|---|---|
| Training | Fit the model parameters |
| Evaluation | Select hyperparameters, thresholds and early stopping criteria |
| Testing | Final reporting |

This split is kept constant across models, feature sets, temporal windows and scenarios.

## 5. Models

The evaluated model families are:

### SVM

A Support Vector Machine is used as a strong classical nonlinear baseline. A standard configuration uses an RBF kernel, feature standardization and class balancing.

Typical setup:

```text
Pipeline(StandardScaler, SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced"))
```

### Random Forest

Random Forest is used as an ensemble baseline. It is useful because it can model nonlinear interactions and tends to be robust to feature scaling.

Typical setup:

```text
RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=<seed>)
```

### ANN / MLP

A dense neural network is used to model nonlinear interactions among engineered features.

Typical setup:

```text
MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    batch_size=128,
    learning_rate_init=1e-3,
    max_iter=200,
    early_stopping=True,
    n_iter_no_change=10
)
```

### CNN / 1D CNN

A lightweight convolutional model is used for temporal or sequence-like representations, especially in the landmark-based branch.

Typical conceptual architecture:

```text
Conv1D -> GlobalAveragePooling1D -> Dropout -> Dense -> Sigmoid
```

## 6. Feature evaluation levels

### 6.1 Individual-feature experiments

Each feature is evaluated by itself. This experiment identifies whether a single facial signal can achieve useful discrimination.

Important individual features include:

- `ear_mean`;
- `perclos`;
- `blinks_per_min`;
- `mcd_sec`;
- `mar_mean`;
- `mar_max`;
- `yaw_range`;
- `tilt_var`;
- `eyecurv_mean`;
- `time_eyecurv_high_sec`.

Main finding: `ear_mean` is the strongest individual feature across the study, while `mar_max` becomes more relevant in longer windows.

### 6.2 Core-set experiments

Features are grouped by facial region or function:

| Feature set | Meaning |
|---|---|
| `eyes` | Eye closure and eye-opening dynamics |
| `mouth` | Mouth opening and yawn-related behavior |
| `pose` | Head orientation and head movement |
| `curvature` | Eyelid curvature descriptors |
| `quality` | Tracking validity and FPS-related controls |

The experiments also evaluate combinations such as:

- `eyes+mouth`;
- `eyes+pose`;
- `eyes+curvature`;
- `eyes+mouth+pose`;
- `eyes+pose+curvature`;
- `eyes+mouth+curvature`;
- `full_core_set`.

Main finding: `eyes+mouth+pose` is the most consistent compact group, while the full core set is useful when maximizing performance is more important than minimizing latency.

## 7. Benchmark criteria

To avoid overinterpreting marginal configurations, the main result visualizations focus on models that satisfy the following benchmark:

```text
accuracy >= 0.70
recall >= 0.85
F1 >= 0.75
```

This benchmark emphasizes recall because missing a drowsy state is more critical than issuing an occasional false alert in a safety-oriented application.

For single-feature analysis, the F1 criterion is interpreted more flexibly, because the purpose is exploratory: identifying which individual signals are most informative.

## 8. Static evaluation procedure

For each window/hop tag, each model and each feature set:

1. Load the corresponding window-level dataset.
2. Select the columns belonging to the current feature set.
3. Split the data using the predefined subject-wise split.
4. Fit the model on the training split.
5. Tune or validate using the evaluation split.
6. Report final metrics on the testing split.
7. Save global metrics and scenario-level metrics.

Expected output files:

```text
results/metrics_overall.csv
results/metrics_by_scenario.csv
results/metrics_by_single_feature_overall.csv
results/metrics_by_single_feature_scenario.csv
```

## 9. Scenario-level evaluation

Performance is reported both globally and by scenario:

- `noglasses`;
- `glasses`;
- `sunglasses`;
- `night_noglasses`;
- `night_glasses`.

Scenario-level reporting is important because the difficulty of the visual task changes depending on glasses, sunglasses and night conditions.

## 10. Main observed patterns

### 10.1 Temporal window behavior

Very short windows provide low latency but less temporal context. In the study, the `win2_hop1` configuration is often too short for many core-set combinations to reach the benchmark.

Intermediate and longer windows increase performance because they capture more stable drowsiness patterns such as prolonged eye closure, repeated blinking, yawning and head movement.

The best static performance appears in longer windows, especially `win6_hop3` and `win8_hop4`, but runtime deployment must also consider detection delay.

### 10.2 Core-set behavior

The most reliable feature groups are:

1. `eyes+mouth+pose`;
2. `full_core_set`;
3. `eyes+pose`;
4. `eyes+pose+curvature`.

`eyes+mouth+pose` is especially relevant because it combines three complementary sources of information:

- eye closure and eye-opening level;
- yawning or mouth opening;
- head-posture changes.

### 10.3 Individual-feature behavior

The strongest individual feature is `ear_mean`. It is robust even in short windows because it directly captures the average degree of eye opening.

`mar_max` becomes more informative in longer windows, where yawning episodes are more likely to be fully represented.

No single feature reaches the strongest multi-feature results, confirming that drowsiness is better captured as a combination of facial signals.

### 10.4 Model behavior

ANN and CNN tend to lead global performance, especially in longer windows and richer feature sets. Random Forest is competitive in small and intermediate windows. SVM remains a stable baseline across the study, usually below the best neural configurations but still useful for compact feature sets.

## 11. Reporting tables and plots

Recommended reporting outputs:

```text
results/report/metrics/
├── core_sets_leaderboard.csv
├── single_features_leaderboard.csv
├── metrics_by_model.csv
├── metrics_by_window.csv
└── metrics_by_scenario.csv
```

Recommended plots:

- F1 by model and feature set;
- benchmark-filtered leaderboard per window/hop;
- scenario-level heatmaps;
- single-feature ranking;
- model comparison across temporal windows.

## 12. Reproducibility notes

To reproduce the experiments:

1. Confirm that all frame-level feature CSVs exist.
2. Generate window-level CSV files for all temporal tags.
3. Verify that each window has `label_ratio` and `label_win`.
4. Use the same subject split for all experiments.
5. Run static evaluation for all models and feature sets.
6. Export overall and scenario-level metrics.
7. Apply the benchmark filter only during reporting, not during model training.
8. Keep random seeds fixed when comparing models.

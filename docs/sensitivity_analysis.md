# Sensitivity Analysis

This document summarizes the sensitivity and interpretability analyses used to understand which features and facial regions drive the drowsiness detection models.

## 1. Purpose

The sensitivity analysis was designed to answer two questions:

1. Which engineered facial features contribute most to the model predictions?
2. Which facial landmark regions are most informative when the model uses raw facial geometry?

Two complementary methods are used:

- global permutation importance;
- local perturbation analysis using `f(x + epsilon)`.

These methods are applied both to engineered window-level features and, in a parallel study, to MediaPipe Face Mesh landmarks.

## 2. Global sensitivity: permutation importance

Permutation importance measures how much the model depends on each input variable by breaking the relationship between that variable and the target label.

For a trained model and an evaluation set:

1. Compute the baseline score with the original data.
2. Select one feature.
3. Randomly shuffle that feature across samples.
4. Recompute the score.
5. Measure the performance drop.
6. Repeat the process several times.
7. Average the drops to obtain a stable importance value.

The importance of feature `j` is:

```text
importance_j = baseline_score - permuted_score_j
```

A large positive drop means that the model strongly depends on that feature. A value close to zero means that the feature contributes little under that model and dataset. A negative value can appear when the permutation slightly improves the metric, usually due to noise, redundancy or instability.

## 3. Local sensitivity: f(x + epsilon)

The local perturbation method estimates how much the model output changes when a feature is modified slightly while all other features remain fixed.

For each feature:

1. Select a small perturbation value `epsilon`.
2. Add the perturbation to one feature at a time.
3. Evaluate the model before and after the perturbation.
4. Measure the change in output or performance.
5. Average the result across windows and subjects.

Conceptually:

```text
sensitivity_j = (f(x + epsilon_j) - f(x)) / epsilon
```

This method is useful because it preserves the structure of the dataset and measures local model response instead of destroying a feature distribution through shuffling.

## 4. Why both methods are needed

Permutation importance and local perturbation measure different notions of importance.

| Method | Interpretation | Strength | Limitation |
|---|---|---|---|
| Permutation importance | Global dependency of performance on a feature | Easy to compare across features and models | Can underestimate correlated features |
| `f(x + epsilon)` | Local response of the model to small feature changes | Captures differential behavior near observed samples | Can highlight quality/control variables that are not semantically causal |

Using both helps distinguish stable physiological signals from model-specific or quality-related effects.

## 5. Engineered-feature sensitivity

The engineered-feature sensitivity analysis is applied to models trained on temporal window features such as:

- `mcd_sec`;
- `ear_mean`;
- `blinks_per_min`;
- `perclos`;
- `mar_max`;
- `tilt_var`;
- `yaw_range`;
- `eyecurv_mean`;
- `time_eyecurv_high_sec`;
- `valid_ratio`;
- `eye_valid_ratio`.

The analysis is performed for each:

- model family;
- window/hop configuration;
- scenario;
- feature set or full feature group.

## 6. Main findings from permutation importance

The global permutation results show that a small group of features dominates the ranking for most models:

| Feature | Interpretation |
|---|---|
| `mcd_sec` | Longest continuous eye-closure duration |
| `ear_mean` | Average eye-opening level |
| `blinks_per_min` | Blink dynamics |
| `mar_max` | Strong mouth opening / yawning |
| `tilt_var` | Head-posture variation |

For ANN, CNN and SVM, `mcd_sec` is especially influential, with a much larger importance score than most remaining variables. This indicates that long eye-closure episodes are a central signal for drowsiness.

`ear_mean` and `blinks_per_min` also appear consistently among the top variables. Together, they represent both static eye-opening level and dynamic blinking behavior.

`mar_max` contributes by capturing pronounced mouth openings, which are associated with yawning. `tilt_var` captures head movement and instability, which can reflect nodding or loss of postural control.

Random Forest shows a slightly different ranking: the importance of `mcd_sec` decreases, while `ear_mean`, `mar_max` and `tilt_var` remain highly relevant. This is consistent with the threshold-based behavior of tree ensembles, which may distribute importance differently across correlated or partially redundant variables.

## 7. Low-importance features

Some variables show near-zero or slightly negative importance in the global permutation analysis, including:

- eye-valid frames;
- time with high head tilt;
- maximum eyelid curvature;
- mean eyelid curvature;
- time with high mouth opening;
- time with high eyelid curvature.

This does not necessarily mean that these measurements are useless in all contexts. It means that, in the trained models and evaluated configurations, they did not add much information beyond the stronger variables such as eye-closure duration, EAR, MAR and head-pose variation.

Possible explanations:

- redundancy with stronger features;
- insufficient stability of the measurement;
- noise in the extraction process;
- weak relation with the binary window label;
- model preference for simpler threshold-like signals.

## 8. Main findings from local f(x + epsilon) sensitivity

The local perturbation analysis produces a different but complementary pattern. In ANN, CNN and SVM, `eye_valid_ratio` or related eye-valid frame indicators can appear as highly sensitive variables.

This should be interpreted carefully. A high local sensitivity for a validity indicator does not mean that it is a physiological drowsiness cue. Instead, it suggests that the model reacts strongly to small changes in tracking quality. In practice, this variable works more as a data-quality proxy than as a direct behavioral feature.

From an implementation perspective, this is still useful: eye-valid ratio can help determine whether a window should be trusted, down-weighted or ignored.

## 9. Interpretation guidelines

When reading the sensitivity results:

- treat `mcd_sec`, `ear_mean`, `blinks_per_min`, `mar_max` and `tilt_var` as the main physiological drivers;
- treat `valid_ratio` and `eye_valid_ratio` mainly as quality-control variables;
- do not overinterpret near-zero curvature importances as proof that eyelid curvature is irrelevant in general;
- compare results across models and windows before drawing conclusions;
- prioritize stable patterns across scenarios over isolated peaks.

## 10. Landmark-based sensitivity

A parallel analysis uses the 468 MediaPipe Face Mesh landmarks directly. Instead of engineered features, each window is represented as a sequence of normalized `(x, y)` landmark coordinates.

The goals are:

1. test whether raw facial geometry can support drowsiness classification;
2. identify facial regions that carry discriminative information;
3. compare landmark-level importance with engineered-feature conclusions.

## 11. Landmark permutation importance

For each landmark:

1. Select its `(x, y)` coordinate sequence.
2. Shuffle that landmark across examples.
3. Evaluate the drop in AUC.
4. Repeat and average the result.

The analysis can be extended to pairs of landmarks. If permuting two landmarks jointly produces a larger effect than either point alone, the pair is considered informative as a relationship.

Landmark-pair analysis can then be converted into clusters by building a graph:

- nodes are landmarks;
- edges connect strongly interacting landmark pairs;
- connected components represent spatial clusters.

## 12. Landmark local perturbation

The local landmark perturbation method applies small coordinate displacements to each landmark and measures how the model output changes.

This identifies regions where the model is locally sensitive to small geometric changes.

## 13. Main landmark-level findings

Across window configurations, the most relevant landmarks concentrate around the eye region, especially the eyelid contour of the eye farther from the camera angle. This pattern is consistent with the engineered-feature results, where eye-related variables dominate the predictive signal.

Permutation-based landmark visualizations show strong importance around:

- upper eyelid contours;
- regions immediately surrounding the eye;
- the eye farther from the camera;
- secondary contributions from nose, mouth, forehead and facial contour depending on the window length.

Short windows show a more distributed pattern, including nose, contour and central-face points. Intermediate windows concentrate more strongly around eyelid regions. Longer windows include some additional mouth and head-pose-related regions, while the eye remains the dominant signal.

Local landmark perturbation tends to emphasize both eyelid curves more directly, reinforcing the idea that small geometric changes around the eyes are relevant for drowsiness classification.

## 14. Relationship between engineered and landmark analyses

The engineered-feature analysis and the landmark-level analysis support the same broad conclusion:

```text
Eye dynamics are the most stable and discriminative source of information.
```

However, they differ in detail:

- engineered curvature features may show low global permutation importance;
- landmark perturbation can still reveal strong eyelid-contour sensitivity;
- this suggests that the raw geometry contains information that may not be fully captured by the handcrafted curvature summary.

This distinction is important for future work: eyelid curvature should not be discarded only because a specific engineered curvature feature showed low importance. It may need a better representation.

## 15. Recommended output files

Suggested outputs for sensitivity reporting:

```text
results/report/sensitivity/
├── permutation_importance_overall.csv
├── permutation_importance_by_scenario.csv
├── local_fxe_importance_overall.csv
├── local_fxe_importance_by_scenario.csv
├── feature_importance_rankings.csv
└── plots/
```

For landmark analysis:

```text
results/report/landmarks/
├── landmark_permutation_importance.csv
├── landmark_local_sensitivity.csv
├── landmark_pair_strength.csv
├── landmark_clusters.csv
└── visualizations/
```

## 16. Practical conclusions

The sensitivity analysis supports the following practical design choices:

- prioritize eye-related features in a lightweight real-time implementation;
- include mouth and pose features to improve robustness;
- use validity indicators as quality-control signals;
- prefer `eyes+mouth+pose` as a compact and interpretable feature set;
- keep landmark-based analysis as a promising direction for discovering richer spatial patterns.

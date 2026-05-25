# Methodology

This document summarizes the methodological pipeline used to evaluate facial features for driver drowsiness detection in the context of the WakeUp Driver case study.

## 1. Objective

The objective of the methodology is to build a reproducible computer-vision and machine-learning pipeline capable of detecting driver drowsiness from facial visual cues. The pipeline starts from raw videos, extracts facial landmarks and derived facial features, aggregates them into temporal windows, trains several binary classifiers, evaluates static and simulated runtime performance, and compares the proposed approach against a native simulation of WakeUp Driver.

The methodological design follows these principles:

- use a public dataset with frame-level labels;
- keep subject-wise separation between training, evaluation and testing;
- evaluate both individual facial features and grouped feature sets;
- analyze performance globally and by scenario;
- include both predictive performance and response latency;
- interpret the learned models using global and local sensitivity analysis.

## 2. Dataset

The experiments use the NTHU Driver Drowsiness Detection Dataset. The dataset contains facial videos of drivers recorded under controlled but realistic conditions. Videos are available in `.avi` format, with a resolution of 640x480 pixels and frame rates of either 30 FPS or 15 FPS depending on the scenario.

The dataset includes frame-level labels that identify whether each frame corresponds to a drowsy or non-drowsy state. This is essential because the proposed pipeline aggregates frame-level information into temporal windows and then assigns one binary label to each window.

The dataset covers five visual scenarios:

| Scenario | Description | Typical FPS |
|---|---|---:|
| `noglasses` | Daytime, no glasses | 30 |
| `glasses` | Daytime, transparent glasses | 30 |
| `sunglasses` | Daytime, sunglasses | 30 |
| `night_noglasses` | Nighttime, no glasses | 15 |
| `night_glasses` | Nighttime, transparent glasses | 15 |

These scenarios allow the evaluation of robustness under partial occlusions, lighting variation, and changes in eye visibility.

## 3. Subject-wise data split

The dataset is handled using a strict subject-wise split:

| Split | Purpose | Subjects |
|---|---|---:|
| Training | Model fitting | 18 |
| Evaluation / validation | Hyperparameter selection, thresholds and early stopping | 4 |
| Testing | Final reporting on unseen subjects | 14 |

This separation prevents identity leakage. The same split is used consistently across feature extraction, window segmentation, model training, sensitivity analysis, runtime evaluation, image-quality experiments and WakeUp Driver comparison.

## 4. Frame extraction and preprocessing

The first stage decomposes each input video into ordered frames. For every extracted frame, the pipeline keeps metadata such as:

- video identifier;
- subject identifier;
- scenario;
- frame index;
- timestamp;
- frame-level ground truth label;
- effective FPS.

The extracted frames are later aligned with their corresponding labels. This creates the base representation used by the feature extraction stage.

Expected outputs:

```text
data/frames/<video_id>/<frame_id>.jpg
```

or, depending on the repository structure:

```text
NTHU_DDD/frames/<video_id>/<frame_id>.jpg
```

## 5. Facial landmark extraction

Facial landmarks are estimated on each frame using a facial landmark detector, mainly MediaPipe Face Mesh in the proposed pipeline. MediaPipe Face Mesh provides 468 facial landmarks, which are used in two ways:

1. to compute engineered facial features such as EAR, MAR, head pose and eyelid curvature;
2. to run a parallel landmark-based study using the raw landmark geometry directly.

For each frame, the pipeline stores landmark coordinates, tracking validity indicators and feature-specific validity flags. Invalid or low-confidence detections are preserved through quality variables instead of being silently discarded, because tracking quality can influence both model behavior and runtime robustness.

## 6. Frame-level engineered features

The following facial feature families are extracted from the landmarks and/or local regions of interest:

### Eye-related features

- Eye Aspect Ratio (EAR);
- eye-closure indicators;
- PERCLOS;
- blink frequency;
- maximum closed duration (MCD);
- eye-valid frame ratio.

### Mouth-related features

- Mouth Aspect Ratio (MAR);
- maximum MAR;
- mean MAR;
- time with high mouth opening;
- yawn-related indicators.

### Head-pose features

- pitch;
- yaw;
- roll;
- absolute head tilt;
- head-tilt variance;
- time with high head tilt;
- yaw range.

### Eyelid-curvature features

- mean eyelid curvature;
- maximum eyelid curvature;
- time with high eyelid curvature.

### Quality/control features

- valid frame ratio;
- eye-valid frame ratio;
- effective FPS.

The output of this stage is a per-frame feature table, usually one CSV per video.

Expected output example:

```text
features/<video_id>.csv
```

## 7. Temporal segmentation

Drowsiness is not treated as an isolated frame-level phenomenon. Instead, it is modeled as a temporal pattern. Therefore, frame-level features are aggregated into sliding windows.

The evaluated window/hop configurations are:

| Tag | Window length | Hop length | Overlap |
|---|---:|---:|---:|
| `win2_hop1` | 2 s | 1 s | 50% |
| `win3_hop1` or `win3_hop1_5` | 3 s | 1.5 s | 50% |
| `win4_hop2` | 4 s | 2 s | 50% |
| `win6_hop3` | 6 s | 3 s | 50% |
| `win8_hop4` | 8 s | 4 s | 50% |

The 50% overlap improves temporal resolution while preserving enough context per window.

## 8. Window-level aggregation

For each temporal window, frame-level features are summarized into compact descriptors. Examples include:

- `perclos`;
- `blinks_per_min`;
- `mcd_sec`;
- `ear_mean`;
- `ear_std`;
- `mar_mean`;
- `mar_max`;
- `time_mar_high_sec`;
- `eyecurv_mean`;
- `eyecurv_max`;
- `time_eyecurv_high_sec`;
- `tilt_abs_mean`;
- `tilt_var`;
- `tilt_time_high_sec`;
- `yaw_range`;
- `valid_ratio`;
- `eye_valid_ratio`;
- `fps_used`.

Each window receives a binary label using the ratio of drowsy frames inside the segment:

```text
label_win = 1 if label_ratio >= 0.5 else 0
```

This converts frame-level annotations into window-level ground truth.

## 9. Feature groups

Two complementary evaluation levels are used: individual features and feature groups.

### Individual features

Each feature is evaluated alone to determine how much discriminative power it provides by itself. This helps identify the strongest lightweight candidates for real-time implementation.

### Core feature sets

Feature groups are organized by facial/functional family:

| Core set | Representative features |
|---|---|
| Eyes | PERCLOS, EAR-related descriptors, blink frequency, MCD, eye-valid ratio |
| Mouth | MAR mean, MAR max, high-MAR time |
| Pose | head tilt, tilt variance, high-tilt time, yaw range |
| Curvature | eyelid-curvature mean, maximum and high-curvature time |
| Quality | valid ratio, eye-valid ratio, FPS |

For compact model comparisons, the reduced representative groups can be:

| Reduced group | Representative variables |
|---|---|
| Eyes | `perclos`, `ear_mean` |
| Mouth | `mar_mean` |
| Pose | `yaw_range`, `tilt_var` |
| Curvature | `time_eyecurv_high_sec` |

Combinations such as `eyes+mouth+pose`, `eyes+pose`, `eyes+pose+curvature` and the full core set are evaluated to measure synergy among facial regions.

## 10. Classification

The task is formulated as binary classification at window level:

```text
non-drowsy = 0
drowsy = 1
```

The evaluated model families are:

| Model | Role in the study |
|---|---|
| SVM | Classical nonlinear classifier, useful for high-dimensional feature spaces |
| Random Forest | Ensemble baseline with interpretable feature usage and robust threshold behavior |
| ANN / MLP | Dense neural network over engineered window features |
| CNN / 1D CNN | Neural model that can exploit local patterns in feature sequences or landmark sequences |

The main metrics are:

- accuracy;
- precision;
- recall;
- F1-score;
- AUC.

A benchmark filter is used in the results discussion to focus on configurations that reach at least:

```text
accuracy >= 0.70
recall >= 0.85
F1 >= 0.75
```

For single-feature experiments, the F1 criterion may be relaxed slightly to identify strong individual variables even when they do not reach the full multi-feature benchmark.

## 11. Simulated runtime evaluation

In addition to static window-level classification, the pipeline simulates runtime operation by processing windows in temporal order. The runtime simulation applies temporal smoothing using a `k-of-m` rule:

```text
raise an alert only if at least k of the last m predictions are positive
```

This reduces transient false positives.

Latency is measured from the first real transition to a drowsy state until the first confirmed positive prediction after that transition. The timestamp of each prediction is the end time of the corresponding window.

The runtime analysis reports:

- accuracy;
- precision;
- recall;
- F1;
- AUC;
- mean latency;
- median latency;
- results by scenario;
- results by feature set and model.

## 12. Sensitivity and interpretability

The methodology includes two complementary interpretability approaches:

### Global sensitivity: permutation importance

Each feature is randomly shuffled while the rest of the input remains unchanged. The decrease in model performance is used as an importance score.

This method answers:

```text
How much does model performance depend on this feature globally?
```

### Local sensitivity: f(x + epsilon)

Each feature is perturbed by a small controlled value while the remaining features stay fixed. The change in model output is used as a local sensitivity score.

This method answers:

```text
How much does the model output change when this feature changes slightly?
```

Using both methods makes the interpretation more robust, because permutation importance captures global dependency while local perturbations capture differential response around the observed samples.

## 13. Direct landmark-based parallel study

In addition to engineered features, a parallel study uses the 468 MediaPipe landmarks directly. Each temporal window is represented as a short sequence of normalized `(x, y)` landmark coordinates.

The purpose is to evaluate whether a model can detect drowsiness from facial geometry without manually defining EAR, MAR, PERCLOS or pose variables. This study also allows spatial interpretation of which facial points are most informative.

The landmark study applies:

- a temporal CNN over landmark sequences;
- landmark-level permutation importance;
- landmark-level local perturbation analysis;
- cluster analysis over important landmark pairs.

## 14. Image-quality robustness study

The pipeline is also evaluated under controlled image degradation. Three image-quality conditions are considered:

| Condition | Description |
|---|---|
| 100% | Original videos |
| 50% | Downsampled version |
| 25% | Strongly downsampled version |

The study uses the `win4_hop2` configuration as the fixed temporal reference. The same splits, feature sets and models are used across qualities, so performance differences can be attributed mainly to spatial resolution changes.

## 15. WakeUp Driver comparison

The final methodological component is a native simulation of WakeUp Driver. This simulation is run over the same NTHU windows and the same splits used by the proposed pipeline.

WakeUp Driver is represented as a rule-based system using:

- eye state and eye closure;
- EAR;
- MAR and yawn detection;
- microsleep events;
- blink rate over a recent temporal window;
- a scalar drowsiness score normalized for AUC computation.

The comparison uses the same evaluation unit, the same metrics and the same latency definition as the proposed pipeline. This makes the comparison fair and directly interpretable.

## 16. Recommended reproducibility checklist

Before running experiments, verify that:

- the subject split files are fixed and versioned;
- video FPS is correctly assigned by scenario;
- frame labels are aligned with extracted frames;
- all feature CSVs include validity indicators;
- window labels are computed with the same `label_ratio >= 0.5` rule;
- model results are saved with the window/hop tag in the filename;
- runtime summaries and WakeUp Driver summaries use the same temporal tags;
- all reports distinguish global results from scenario-level results.

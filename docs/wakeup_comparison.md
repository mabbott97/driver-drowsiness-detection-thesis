# WakeUp Driver Comparison

This document summarizes the native comparison between the proposed drowsiness detection pipeline and the simulated WakeUp Driver baseline.

## 1. Purpose

The goal of the comparison is to evaluate whether the proposed feature-based and learning-based pipeline improves over the original WakeUp Driver logic under the same experimental conditions.

The comparison is designed to be fair by using:

- the same NTHU dataset;
- the same subject-wise splits;
- the same temporal windows;
- the same unit of evaluation;
- the same performance metrics;
- the same latency definition.

## 2. WakeUp Driver baseline

WakeUp Driver is represented as a rule-based or semi-rule-based drowsiness detection system that combines three main types of visual evidence:

1. eye state and eye closure;
2. mouth opening and yawning;
3. microsleep events.

The simulated system works at frame/window level and produces a scalar drowsiness score.

## 3. WakeUp Driver signals

### 3.1 Eye state

The system estimates whether the eyes are open or closed. This can involve:

- eye ROI extraction;
- binary open/closed classification;
- EAR computation;
- blink and closure tracking.

### 3.2 Mouth opening

The system estimates mouth opening using MAR and yawn-related thresholds. Sustained high mouth opening contributes to the drowsiness score.

### 3.3 Microsleeps

A microsleep event is detected when both eyes remain closed for approximately 0.7 seconds.

### 3.4 Blink rate

Blink behavior is accumulated over a recent temporal window, such as 60 seconds, to estimate whether the driver is showing abnormal blink dynamics.

## 4. WakeUp Driver score

The WakeUp Driver simulation combines evidence into a scalar score:

```text
S in [0, 100]
```

The score increases when the system detects:

- prolonged eye closure;
- frequent blink activity;
- yawning;
- microsleep events.

For AUC computation, the score is normalized to:

```text
S_norm in [0, 1]
```

For discrete metrics such as accuracy, precision, recall and F1, a fixed threshold is applied, for example:

```text
drowsy = 1 if S >= 50 else 0
```

## 5. Evaluation protocol

The WakeUp Driver simulation is applied to the same windows as the proposed pipeline.

For each window:

1. Sample or process frames inside the window.
2. Detect the face.
3. Estimate facial points.
4. Extract eye regions.
5. Infer eye state.
6. Compute EAR and MAR.
7. Update blink, yawn and microsleep counters.
8. Compute the WakeUp Driver score.
9. Assign a binary prediction using the fixed threshold.
10. Store the continuous score for AUC.

The same process is repeated for all temporal tags:

```text
win2_hop1
win3_hop1_5
win4_hop2
win6_hop3
win8_hop4
```

## 6. Fair-comparison criteria

The comparison uses the following controls:

| Criterion | Description |
|---|---|
| Same windows | Both systems classify the same temporal segments |
| Same split | Both systems use the same train/eval/test partition |
| Same unit | Metrics are computed per window, not per frame |
| Same metrics | Accuracy, precision, recall, F1 and AUC |
| Same latency rule | Latency is measured from the first real drowsy transition to the first positive detection |
| Same scenario reporting | Results are reported overall and by scenario |

This avoids comparing the proposed method and WakeUp Driver under different assumptions.

## 7. Proposed pipeline configurations used in the comparison

The comparison uses the best configurations from the experimental study, especially:

- `CNN + eyes+mouth+pose`;
- `CNN + full core set`;
- `ANN + full core set`;
- `ANN + eyes+mouth+pose`;
- `RF + full core set`;
- `SVM + eyes+mouth+pose`;
- `CNN + landmarks` in configurations where the landmark model is competitive.

The exact top models depend on the window/hop configuration.

## 8. F1 comparison by window

Across all window/hop settings, the proposed pipeline outperforms the WakeUp Driver simulation in F1.

### win2_hop1

The best proposed models reach approximately 0.775-0.80 F1. WakeUp Driver remains below 0.60 F1. This shows that the proposed pipeline performs better even under short-window conditions.

### win3_hop1_5

The best proposed models reach or exceed approximately 0.80 F1. The landmark-based CNN can also become competitive in this setting. WakeUp Driver remains around 0.60 F1.

### win4_hop2

The best proposed models exceed 0.80 F1. WakeUp Driver reaches approximately 0.625 F1. This configuration is important because it is also used as the reference window in the image-quality study.

### win6_hop3

The strongest proposed configurations reach approximately 0.825-0.85 F1. WakeUp Driver is around 0.65 F1.

### win8_hop4

The strongest proposed configurations reach approximately 0.85 F1. WakeUp Driver reaches around 0.675 F1.

## 9. Latency comparison

The proposed pipeline also improves latency.

### win2_hop1

Proposed models detect drowsiness in approximately 2-3 seconds, while WakeUp Driver exceeds 7 seconds.

### win3_hop1_5

The best proposed models range from under 2 seconds to around 4 seconds. WakeUp Driver exceeds 10 seconds.

### win4_hop2

The best proposed models are around 3-6 seconds, while WakeUp Driver exceeds 14 seconds.

### win6_hop3

The best proposed models are around 5-7.5 seconds. WakeUp Driver exceeds 22.5 seconds.

### win8_hop4

The best proposed models range from around 8-14 seconds. WakeUp Driver exceeds 30 seconds.

## 10. Main conclusion

In the F1-latency plane, the WakeUp Driver simulation is systematically dominated by the proposed pipeline. For every temporal configuration, there is at least one proposed model that achieves both:

- higher F1;
- lower latency.

This is the central result of the comparison.

## 11. Why the proposed pipeline improves over WakeUp Driver

The proposed pipeline improves over WakeUp Driver because it uses:

- learned classifiers instead of only fixed rules;
- temporal feature aggregation;
- richer eye dynamics;
- mouth and pose features;
- multi-feature combinations;
- subject-wise model evaluation;
- smoothing for runtime stability;
- model-specific optimization and validation.

WakeUp Driver is interpretable and practical, but its fixed thresholds are less flexible under inter-subject variation, lighting changes, glasses, sunglasses and different facial geometries.

## 12. Strengths of WakeUp Driver

Despite being outperformed, WakeUp Driver has important strengths:

- simple logic;
- transparent score construction;
- low conceptual complexity;
- practical mobile-app orientation;
- direct relation to intuitive drowsiness signs;
- easy debugging and rule inspection.

These strengths make it a useful baseline and a good foundation for future integration with the proposed learned models.

## 13. Limitations of the WakeUp Driver simulation

The comparison has the following limitations:

- the simulation may not reproduce every implementation detail of the original mobile app;
- the detector depends on face and eye tracking quality;
- fixed thresholds may not adapt well to different users;
- dlib-style 68-point landmarks may degrade under occlusion or low light;
- the comparison is based on a controlled dataset, not long real-world driving sessions;
- runtime latency is simulated from windows and does not fully capture mobile hardware constraints.

## 14. Recommended interpretation

The comparison should not be read as a rejection of WakeUp Driver. Instead, it shows that WakeUp Driver can be strengthened by replacing or complementing its rule-based core with learned temporal models and better-selected facial features.

A practical integration path would be:

1. keep the WakeUp Driver app structure and alert interface;
2. replace the internal drowsiness scoring logic with an `eyes+mouth+pose` classifier;
3. keep simple rules as fallback safeguards;
4. use validity indicators to avoid alerts when tracking quality is poor;
5. calibrate thresholds per device and camera angle;
6. validate with real mobile runtime tests.

## 15. Suggested reporting files

Suggested comparison outputs:

```text
results/compare_wakeup/
├── wakeup_predictions_<TAG>.csv
├── wakeup_summary_<TAG>.csv
├── proposed_vs_wakeup_f1_<TAG>.csv
├── proposed_vs_wakeup_latency_<TAG>.csv
└── proposed_vs_wakeup_tradeoff_<TAG>.csv
```

Suggested figures:

```text
results/report/compare/
├── f1_comparison_by_window.png
├── latency_comparison_by_window.png
├── f1_latency_tradeoff_win2_hop1.png
├── f1_latency_tradeoff_win4_hop2.png
└── f1_latency_tradeoff_win8_hop4.png
```

## 16. Final recommendation

For future versions of WakeUp Driver, the most promising replacement candidate is a compact learned classifier based on:

```text
eyes + mouth + pose
```

This configuration offers the best balance between interpretability, performance and runtime feasibility. The full core set can be considered when maximum accuracy is preferred, while `eyes+pose` can be considered when latency must be minimized.

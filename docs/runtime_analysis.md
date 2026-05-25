# Runtime Analysis

This document describes the simulated runtime evaluation used to estimate the practical behavior of the drowsiness detection pipeline.

## 1. Purpose

Static window-level metrics are useful, but they do not fully describe how a drowsiness detector behaves in a real-time application. A model can have high F1 but still react too late. Therefore, the runtime analysis evaluates both:

- detection quality;
- detection latency.

The goal is to identify configurations that are accurate enough and fast enough for a mobile driver-alert system.

## 2. Runtime simulation concept

The runtime simulation processes window predictions in chronological order, as if the detector were receiving a continuous video stream.

For each video and scenario:

1. Generate temporal windows.
2. Compute model probabilities or binary predictions for each window.
3. Sort windows by time.
4. Apply temporal smoothing.
5. Detect the first confirmed drowsiness alert.
6. Compare the detection time against the first real drowsiness transition.
7. Compute latency and classification metrics.

The model is trained on training plus evaluation data and tested only on the testing split for runtime reporting.

## 3. Temporal smoothing

A raw model may produce isolated positive predictions. These can create false alerts if used directly. To reduce this effect, runtime evaluation applies a `k-of-m` smoothing rule.

The rule is:

```text
confirm drowsiness if at least k of the last m predictions are positive
```

This introduces hysteresis and prevents short noisy spikes from immediately triggering an alert.

Examples:

```text
k = 2, m = 3
k = 3, m = 5
```

The exact smoothing parameters can be selected using the evaluation split.

## 4. Latency definition

Latency is measured from the first real transition to drowsiness until the first confirmed model detection after that transition.

The timestamp of a window prediction is defined as the end time of the window.

Formally:

```text
latency = first_confirmed_detection_time - first_true_drowsy_transition_time
```

If no true drowsiness event exists, latency is not computed. If a real event exists but the model never confirms it, latency is considered unavailable for that sequence.

This avoids rewarding detections that occur before the real event.

## 5. Metrics reported

Runtime evaluation reports the same classification metrics used in the static experiments:

- accuracy;
- precision;
- recall;
- F1-score;
- AUC.

It also reports:

- mean latency;
- median latency;
- number of valid latency events;
- scenario-level latency;
- feature-set-level latency.

## 6. Runtime input files

The runtime analysis expects window-level predictions or enough information to regenerate them.

Typical inputs:

```text
features/windows_all.csv
results/metrics_overall.csv
trained models or reproducible model configs
```

Suggested runtime outputs:

```text
results/runtime_eval/runtime_summary_<TAG>.csv
results/runtime_eval/runtime_by_scenario_<TAG>.csv
results/runtime_eval/runtime_predictions_<TAG>.csv
```

where `<TAG>` is one of:

```text
win2_hop1
win3_hop1_5
win4_hop2
win6_hop3
win8_hop4
```

## 7. Accuracy-latency trade-off

The runtime analysis focuses on the relationship between model quality and response speed.

A good runtime configuration should satisfy:

- high F1 or accuracy;
- high recall;
- low mean and median latency;
- stable behavior across scenarios;
- manageable computational cost.

The main practical region of interest is:

```text
latency < 4 seconds
accuracy > 0.70
```

This region is especially relevant for early alerting, because the driver should be warned quickly after drowsiness begins.

## 8. Core-set runtime behavior

The best trade-offs are obtained by feature groups rather than individual features.

### eyes+mouth+pose

This group provides the most balanced overall trade-off. It combines eye closure, mouth opening and head-pose behavior, producing strong accuracy while keeping latency relatively low.

This is the recommended compact configuration for practical deployment.

### eyes+pose

This group usually has slightly lower accuracy than `eyes+mouth+pose`, but also slightly lower latency. It is useful when the system must prioritize faster response and lower computational cost.

### full core set

The full core set tends to maximize performance, but it increases latency and complexity. It is useful when accuracy is the main goal and a slightly slower response is acceptable.

### eyes+pose+curvature

This group can become competitive in longer windows. Its behavior suggests that curvature may provide complementary information, although its contribution is less stable than the main eye, mouth and pose variables.

## 9. Single-feature runtime behavior

Individual features are not enough to reach the strongest runtime benchmark, but two variables stand out:

### yaw_range

`yaw_range` has very low latency, especially in short windows. Its accuracy is moderate, usually below the benchmark, but it may be useful as a fast auxiliary signal.

### PERCLOS

`perclos` has stronger detection quality than `yaw_range`, but usually higher latency. This makes sense because PERCLOS needs temporal evidence of eye closure and therefore benefits from longer observation windows.

A useful single-feature sweet spot appears around the 3-second window, where PERCLOS balances moderate accuracy with acceptable latency.

## 10. Window-length trade-off

The runtime behavior follows a clear pattern:

| Window type | Advantage | Disadvantage |
|---|---|---|
| Short windows | Fast reaction | Less temporal context and lower stability |
| Intermediate windows | Best balance | Moderate latency |
| Long windows | Higher stability and often higher F1 | Slower alerts |

The study suggests that intermediate windows provide the best operational compromise. Very long windows may improve classification quality but delay the alert, which can be undesirable in a driving context.

## 11. Main observed runtime results

The runtime analysis supports these conclusions:

- multi-feature core sets outperform individual features in the accuracy-latency plane;
- `eyes+mouth+pose` is the strongest compact trade-off;
- `eyes+pose` is useful when minimizing latency is more important;
- the full core set is best when maximizing accuracy is the priority;
- temporal smoothing reduces transient false positives without substantially increasing latency;
- intermediate windows are preferable for deployment because they balance quality and response time.

## 12. Recommended plots

Useful runtime plots include:

- F1 vs. latency;
- accuracy vs. latency;
- recall vs. latency;
- latency distribution by scenario;
- trade-off points by feature set;
- runtime comparison by window/hop;
- WakeUp Driver vs. proposed pipeline in the same F1-latency plane.

Suggested folder:

```text
results/report/runtime/
```

## 13. Practical deployment recommendations

For a mobile drowsiness detector, the runtime analysis suggests the following:

1. Start with `eyes+mouth+pose` as the default feature set.
2. Use an intermediate window such as `win4_hop2` or `win6_hop3`.
3. Apply `k-of-m` smoothing to reduce false alerts.
4. Track both model confidence and feature-validity indicators.
5. Avoid relying on one feature only.
6. Report latency using the end of the window as the prediction timestamp.
7. Recalibrate smoothing thresholds if the system is moved to a new camera or phone.

## 14. Limitations

The runtime evaluation is a simulation. It approximates the behavior of a real-time detector, but it does not fully include:

- mobile CPU/GPU limitations;
- camera initialization delay;
- frame acquisition jitter;
- operating-system scheduling;
- thermal throttling;
- user-specific mounting angle;
- long driving sessions with fatigue accumulation.

Therefore, the runtime results should be interpreted as a controlled estimate of alert behavior, not as a final measurement of production performance.

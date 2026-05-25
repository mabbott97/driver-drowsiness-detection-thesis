# Driver Drowsiness Detection Thesis

Evaluation of facial features and temporal analysis methods for driver drowsiness detection using the NTHU Driver Drowsiness Detection Dataset.

This repository contains the complete experimental pipeline developed for the undergraduate thesis:

> **“Evaluación de diversas características principales faciales para la detección de somnolencia sobre conductores vehiculares: caso WakeUp Driver”**

The study evaluates multiple engineered facial features, temporal aggregation strategies, machine learning classifiers, landmark-based neural approaches, runtime trade-offs, sensitivity analyses, and comparisons against the original WakeUp Driver pipeline.

---

# Objectives

The main objective of this work is to evaluate the effectiveness of different facial characteristics for detecting driver drowsiness using consumer-grade visual systems.

The study focuses on:

- Eye-related metrics
- Mouth-related metrics
- Head pose
- Eyelid curvature
- Temporal dynamics
- Landmark-based neural analysis
- Runtime-performance trade-offs
- Robustness under reduced image quality conditions

---

# Dataset

This work uses the **NTHU Driver Drowsiness Detection Dataset** developed by the Computer Vision Lab of National Tsing Hua University.

The dataset is **NOT included** in this repository.

Access to the dataset must be requested directly from the original authors and must comply with its respective license and usage conditions.

---

# Pipeline Overview

```text
Videos
↓
Frame Extraction
↓
Facial Landmark Extraction (MediaPipe Face Mesh)
↓
Feature Extraction (EAR, MAR, pose, curvature, etc.)
↓
Temporal Window Segmentation
↓
Machine Learning Evaluation
↓
Sensitivity Analysis
↓
Landmark-based Neural Analysis
↓
WakeUp Driver Comparison
↓
Visualization and Reporting
```

---

# Repository Structure

```text
driver-drowsiness-detection-thesis/
│
├── configs/
├── data/
├── docs/
├── models/
├── results/
├── splits/
├── src/
│   ├── preprocessing/
│   ├── features/
│   ├── experiments/
│   └── reporting/
│
├── requirements.txt
├── environment.yml
├── LICENSE
└── README.md
```

---

# Main Features Evaluated

## Eye-related Features

- PERCLOS
- Blink frequency
- EAR mean and variability

## Mouth-related Features

- MAR mean
- MAR peaks
- High-MAR duration

## Head Pose Features

- Yaw range
- Tilt variability
- High-tilt duration

## Eyelid Curvature Features

- Eyelid curvature mean
- Curvature peaks
- High-curvature duration

---

# Temporal Windows

The study evaluates multiple temporal configurations:

| Tag | Window | Hop |
|---|---|---|
| win2_hop1 | 2 s | 1 s |
| win3_hop1 | 3 s | 1 s |
| win4_hop2 | 4 s | 2 s |
| win6_hop3 | 6 s | 3 s |
| win8_hop4 | 8 s | 4 s |

---

# Machine Learning Models

The following models were evaluated:

- Support Vector Machine (SVM)
- Random Forest (RF)
- Artificial Neural Network (ANN)
- Temporal Convolutional Neural Network (CNN)

---

# Landmark-Based Analysis

The repository also includes:

- Temporal neural processing of 468 facial landmarks
- Permutation importance over landmarks
- Local sensitivity analysis (`f(x + ε)`)
- Landmark cluster visualization

---

# Runtime and Trade-off Analysis

The project evaluates:

- Runtime latency
- Accuracy-latency trade-offs
- Feature efficiency
- Robustness under image degradation (100%, 50%, 25%)

---

# Results Highlights

## Accuracy-Latency Trade-off

<p align="center">
  <img src="assets/05_tradeoff_acc_vs_latency_ALL_feature_set_filtered.png" width="700">
</p>

## Landmark Importance Visualization

<p align="center">
  <img src="assets/nn_topK_landmarks_win4_hop2.png" width="700">
</p>

<p align="center">
  <img src="assets/nn_topK_landmarks_win4_hop2_fxeps.png" width="700">
</p>

# Comparison with WakeUp Driver

A comparison against the original WakeUp Driver rule-based pipeline is included.

The study compares:

- F1-score
- AUC
- Latency
- Robustness
- Feature effectiveness


Visualization of Highlighted Results Obtained:

<p align="center">
  <img src="assets/wakeup_vs_pipeline_f1_win4_hop2.png" width="700">
</p>

<p align="center">
  <img src="assets/wakeup_vs_pipeline_f1_latency_win4_hop2.png" width="700">
</p>


---

# Installation

## Using pip

```bash
pip install -r requirements.txt
```

## Using Conda

```bash
conda env create -f environment.yml
conda activate driver-drowsiness-detection-thesis
```

---

# Reproducibility

## 1. Extract frames

```bash
python src/preprocessing/extract_frames.py
```

## 2. Extract facial features

```bash
python src/features/extract_frame_features.py
```

## 3. Dump raw landmarks

```bash
python src/features/dump_landmarks.py
```

## 4. Generate temporal windows

```bash
python src/preprocessing/segment_windows.py
```

## 5. Train and evaluate models

```bash
python src/experiments/train_eval.py
```

## 6. Runtime evaluation

```bash
python src/experiments/runtime_eval.py
```

## 7. Sensitivity analysis

```bash
python src/experiments/sensitivity_permutation.py
python src/experiments/sensitivity_fxe.py
```

## 8. Landmark neural analysis

```bash
python src/experiments/landmark_permutation.py
python src/experiments/landmark_sensitivity_fxeps.py
```

## 9. WakeUp Driver comparison

```bash
python src/experiments/compare_wakeup.py
```

## 10. Generate reports

```bash
python src/reporting/metrics_benchmarks.py
python src/reporting/runtime_tradeoffs.py
python src/reporting/sensitivity_plots.py
python src/reporting/landmarks_analysis_viz.py
python src/reporting/wakeup_vs_pipeline.py
```

---

# Author

Martin Abbott  
Computer Science Engineer  
Universidad Técnica Federico Santa María (UTFSM)  
Valparaíso, Chile

---

# License

This repository is licensed under the MIT License.

The license applies exclusively to the source code and documentation contained in this repository.

External datasets and pretrained models retain their respective original licenses and ownership.
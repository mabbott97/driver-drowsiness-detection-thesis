# Data Directory

This directory contains the intermediate and generated data used throughout the driver drowsiness detection study.

The original NTHU Driver Drowsiness Detection Dataset is NOT included in this repository.

The dataset was used exclusively for academic research purposes under permission from the Computer Vision Lab of National Tsing Hua University.

Users interested in reproducing the experiments must obtain access to the dataset directly from the original authors and comply with its corresponding license and usage conditions.

---

## Directory Structure

### `raw/`

Contains the original NTHU Driver Drowsiness Detection Dataset videos and labels.

Not included in this repository.

---

### `frames/`

Stores frames extracted from the original videos using:

```bash
python src/preprocessing/extract_frames.py
```

---

### `features/`

Contains per-frame extracted facial features such as:

- EAR
- MAR
- head pose
- eyelid curvature
- blink-related features

Generated using:

```bash
python src/features/extract_frame_features.py
```

---

### `landmarks/`

Contains raw MediaPipe Face Mesh landmarks (`.npz`) generated from extracted frames.

Generated using:

```bash
python src/features/dump_landmarks.py
```

---

### `windows/`

Contains temporally segmented window-based datasets used for training and evaluation.

Generated using:

```bash
python src/preprocessing/segment_windows.py
```
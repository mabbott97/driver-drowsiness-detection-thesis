# Models Directory

This directory stores trained models and external model dependencies used throughout the study.

Large pretrained models and external dependencies are not included in this repository.

---

## WakeUp Driver Models

The original WakeUp Driver pipeline depends on external pretrained models such as:

- facial landmark predictors
- eye state CNN models
- yawn detection models

These models are referenced for research comparison purposes only.

Users must obtain the corresponding pretrained models from their respective original sources if reproduction of the WakeUp Driver comparison is desired.

---

## Recommended Usage

Place external pretrained models inside:

```text
models/wakeup_models/
```

Examples:

```text
models/wakeup_models/shape_predictor_68_face_landmarks.dat
models/wakeup_models/eye_status_model.h5
models/wakeup_models/modelo_bostezos_mar.pkl
```
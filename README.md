# Image Quality Classification for VIO

An OpenCV + machine learning pipeline that decides whether a camera frame is **good enough to feed into a Visual-Inertial Odometry (VIO) system**, or should be rejected before it corrupts the pose estimate.

Each frame is reduced to three image-quality features (brightness, blurriness, SNR) with OpenCV, and a Random Forest classifies it by **light condition × blur level × noise level**. On the held-out test set the model reaches **98% accuracy**.

---

## Why this matters

VIO systems (e.g. on drones) track visual landmarks from frame to frame. Three kinds of bad frames break that tracking:

| Problem | What happens to the image | Why VIO fails |
|---|---|---|
| **Motion blur** | Sharp edges and corners get smeared across many pixels | The tracker can't locate a feature's exact centre, so frame-to-frame matching fails |
| **Sensor noise** | Random static covers the image | Noise patterns don't repeat in the next frame, so "landmarks" made of noise vanish and the pose drifts |
| **Too dark / too bright** | Pixels get crushed to black or clipped to white | Gradients disappear (underexposure), or glare creates fake edges (overexposure), leaving few or misleading features |

**Solution:** filter frames *before* they reach VIO.

```
Image frame n ──► Extract brightness, blur, noise ──► Random Forest ──┬─► Accept ──► VIO
                                                                       └─► Reject (skip, move on to frame n+1)
```

<p align="center">
  <img src="images/training_flow.png" alt="Pre-process and model training flow" width="420">
  &nbsp;&nbsp;
  <img src="images/testing_flow.png" alt="Testing flow: accept or reject each image" width="220">
</p>

Training data is recorded from a camera in a **Gazebo simulation**, pre-processed, split 80/20, and used to train the model. At run time each input image is either accepted as usable for VIO or rejected.

---

## Features

All features come from the grayscale image (`extract_features` in [`extract.py`](extract.py)):

| Feature | How it's computed | Meaning |
|---|---|---|
| **Brightness** | `mean(gray)` | Average pixel intensity (light condition) |
| **Blurriness** | `cv2.Laplacian(gray, CV_64F).var()` | Variance of the Laplacian: high means sharp edges, low means blurry |
| **SNR** | `μ / σ` from `cv2.meanStdDev` | Signal-to-noise ratio: mean intensity over standard deviation |

---

## Labels: 3 × 3 × 3 = 27 classes

Each image gets a label of the form `<light>_<blur>_<noise>`, e.g. `low_light_perfect_blur_heavy_noise`.

- **Light**: taken from the source folder: `perfect_light`, `high_light`, `low_light`
- **Blur** and **Noise**: set by thresholds computed from the clean reference images (`perfect_output/`):

| Tier | Blur (Laplacian variance) | Noise (SNR) |
|---|---|---|
| `perfect_*` | ≥ median of clean images | ≥ median of clean images |
| `low_*` | ≥ 5th percentile of clean images | ≥ 5th percentile of clean images |
| `heavy_*` | below 5th percentile | below 5th percentile |

Because the thresholds are derived from the data itself (`get_baselines`), they adapt to whatever camera or dataset you use.

---

## Data pipeline (`extract.py`)

1. **Baseline:** compute the blur and SNR percentiles from `perfect_output/`.
2. **Augment:** for every image in `perfect_output/`, `high_light_output/` and `low_light_output/`, randomly (50/50 each):
   - apply a **Gaussian blur** with kernel size from {3, 5, 7, 9, 11, 15}
   - add **Gaussian noise** with σ ∈ [10, 60]
3. **Extract** the brightness, blurriness and SNR features.
4. **Label** the image with its 27-class tier label.
5. **Save** the augmented image to `mixed_dataset/` and a row to `final_3tier_dataset.csv`.

Output CSV columns: `Filename, Class_Label, Brightness, Blurriness, SNR`. The included [`final_3tier_dataset.csv`](final_3tier_dataset.csv) holds **7,485 images**.

Example run (thresholds found: blur Perfect ≥ 385.2 / Low ≥ 278.7, SNR Perfect ≥ 1.8 / Low ≥ 1.5):

![extract.py output](images/pipeline_output.png)

---

## Model (`prediction.ipynb`)

- **Classifier:** `RandomForestClassifier(n_estimators=100, random_state=42)`
- **Inputs:** `Brightness`, `Blurriness`, `SNR`
- **Split:** 80 / 20 (5,988 train / 1,497 test)

### Results

| Metric | Score |
|---|---|
| Accuracy | **0.98** |
| Weighted F1 | 0.98 |
| Macro F1 | 0.93 |

The macro score is lower because a few classes are very rare (e.g. `perfect_light_heavy_blur_heavy_noise` has only 3 test samples), so a single mistake drags their per-class score down.

**Feature importance**

| Feature | Importance |
|---|---|
| SNR | 37.7% |
| Brightness | 32.3% |
| Blurriness | 30.0% |

**Feature correlation:** the three features are only weakly correlated (max 0.33 between brightness and SNR), so each one adds separate information.

<p align="center"><img src="images/correlation_matrix.png" alt="Feature correlation matrix" width="520"></p>

**Confusion matrix:** almost all predictions fall on the diagonal. The few errors are mostly between neighbouring noise tiers (e.g. `perfect_noise` vs `low_noise`).

<p align="center"><img src="images/confusion_matrix.png" alt="Random Forest confusion matrix" width="720"></p>

---

## Project structure

```
opencv_final_project/
├── extract.py                # Augmentation, feature extraction, labelling → CSV
├── prediction.ipynb          # Random Forest training, evaluation, plots
├── final_3tier_dataset.csv   # Generated feature dataset (7,485 rows)
├── images/                   # Figures used in this README
└── data/                     # (not tracked) raw images
    └── ori_file/
        ├── perfect_output/
        ├── high_light_output/
        └── low_light_output/
```

`data/` and `mixed_dataset/` are git-ignored.

---

## Getting started

```bash
pip install opencv-python numpy pandas scikit-learn matplotlib seaborn jupyter
```

1. Put your raw images in `data/ori_file/{perfect_output, high_light_output, low_light_output}/`. Baselines are read from the `.jpg` files in `perfect_output/`.
2. Build the dataset:
   ```bash
   python extract.py
   ```
3. Train and evaluate the model:
   ```bash
   jupyter notebook prediction.ipynb
   ```

> Augmentation is random, so each run of `extract.py` produces a slightly different dataset.

---

## Team

- Paveetas Anantachaimontree
- Phuvit Paisuvat
- Noppawit Tharakittikirati

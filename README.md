# PneumoVision: Explainable Pneumonia Detection Using Deep Learning

> ⚠️ **Educational research demonstration — not a medical device.** PneumoVision has not been clinically
> validated and must not be used for diagnosis, triage or treatment decisions.

PneumoVision classifies frontal chest X-rays as **NORMAL** or **PNEUMONIA** using EfficientNetB0 transfer
learning, compares it with a from-scratch CNN baseline, evaluates it with metrics suited to medical
imaging (sensitivity, specificity, ROC-AUC, not only accuracy), and explains each prediction with Grad-CAM in a
Streamlit dashboard.

**Author:** Saad Khazi Ahmed (23911A66H7) · Deep Learning Lab project

**🔗 Live demo: [pneumovision-saad.streamlit.app](https://pneumovision-saad.streamlit.app)**. Pick a sample X-ray
or upload your own and see the prediction with its Grad-CAM heatmap. If the app has been idle, click
"Yes, get this app back up" and allow about a minute for it to start.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pneumovision-saad.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-54%20passing-2ea44f)
![License](https://img.shields.io/badge/code%20license-MIT-blue)

## Screenshots

| X-ray analysis | Grad-CAM explanation |
|---|---|
| ![X-ray analysis page](assets/app_analysis.png) | ![Grad-CAM in the app](assets/app_gradcam.png) |
| **Home** | **Model performance** |
| ![Home page](assets/app_home.png) | ![Model performance page](assets/app_performance.png) |

<!-- RESULTS:START -->
## Current results

Measured by `python -m src.evaluate` on the untouched test split (624 images: 234 NORMAL, 390 PNEUMONIA) at threshold 0.50.
Model: EfficientNetB0 with a frozen backbone, 4 epochs on CPU. No fine-tuning. The baseline CNN has not been trained yet.

| Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 85.10% | 81.94% | 97.69% | 64.10% | 89.12% | 0.9499 |

Confusion matrix: TN 150, FP 84, FN 9, TP 381. The model misses few pneumonia cases but flags many normal images.

| Confusion matrix | ROC curve | Training curves |
|---|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![ROC curve](assets/roc_curve.png) | ![Training curves](assets/training_curves.png) |

**Grad-CAM examples** (test images, original and overlay). Both maps also light up regions outside the lungs,
which is exactly the kind of shortcut Grad-CAM helps reveal:

![Grad-CAM on a PNEUMONIA test image](assets/gradcam_pneumonia.png)
![Grad-CAM on a NORMAL test image](assets/gradcam_normal.png)

The full lab report is in [docs/PneumoVision_Lab_Report.pdf](docs/PneumoVision_Lab_Report.pdf).
<!-- RESULTS:END -->

---

## Features

- **Dataset tooling**: automatic discovery (project `data/`, `PNEUMOVISION_DATA_DIR`, kagglehub cache),
  structure validation, per-split/per-class counts, corrupt / unsupported file detection, optional
  kagglehub download, EDA plots.
- **Leakage-safe splits**: the 16-image official `val/` set is too small for model selection, so by default
  `train/ + val/` are re-split **grouped by patient ID** (`person123_*`, `IM-0115-*`). `test/` is never used
  for training, checkpoint selection, threshold tuning or fine-tuning.
- **Two models**: a compact baseline CNN and EfficientNetB0 (ImageNet) with a frozen backbone, plus an
  optional fine-tuning stage (top layers unfrozen, BatchNorm kept frozen, 100× smaller learning rate).
- **Training**: class weights for the ~3:1 imbalance, conservative augmentation (no horizontal flips),
  EarlyStopping / ModelCheckpoint / ReduceLROnPlateau, seeded runs, history CSV, loss/accuracy curves,
  saved config and metadata.
- **Evaluation**: accuracy, precision, recall/sensitivity, specificity, F1, NPV, balanced accuracy, ROC-AUC,
  average precision, confusion matrix, classification report, ROC & PR curves, JSON report, per-image CSV.
- **Grad-CAM**: class-discriminative heatmaps from the pre-sigmoid logit on `top_activation`, with automatic
  layer detection, overlay at the original resolution and PNG download.
- **Streamlit app**: Home, X-ray Analysis, Model Performance, About. Refuses to predict without a trained
  checkpoint and never shows hardcoded metrics. Uploaded images stay in memory and are not stored.
- **Tests**: 54 pytest cases on synthetic images; no network, Kaggle or ImageNet download required.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        K[Kaggle chest_xray] --> V[data_loader<br/>discover + validate]
        V --> S[patient-grouped split<br/>train / val]
        V --> T[(test split<br/>untouched)]
    end
    subgraph Training
        S --> P[preprocessing<br/>224x224 RGB, 0-255]
        P --> A[augmentation<br/>train only]
        A --> M{model}
        M -->|baseline| B[Small CNN]
        M -->|efficientnet| E[EfficientNetB0<br/>frozen -> fine-tune]
        B & E --> C[(models/*_best.keras<br/>+ metadata.json)]
    end
    T --> EV[evaluate<br/>metrics.json + plots]
    C --> EV
    C --> PR[predict]
    PR --> G[Grad-CAM]
    EV --> UI[Streamlit app]
    PR --> UI
    G --> UI
```

## Tech stack

Python 3.12 · TensorFlow 2.x / Keras 3 · EfficientNetB0 · NumPy · Pandas · Matplotlib · Seaborn ·
scikit-learn · OpenCV · Pillow · Streamlit · Pytest · Git. See `requirements-dev.txt` (full toolchain) and `requirements.txt` (app runtime only).

## Project structure

```
PneumoVision/
├── app.py                  # Streamlit dashboard
├── configs/config.yaml     # all hyper-parameters and paths
├── src/
│   ├── utils.py            # config, seeding, device info, JSON, fixed class order
│   ├── preprocessing.py    # image loading/validation, shared resize, augmentation
│   ├── data_loader.py      # discovery, validation, patient split, tf.data, EDA, CLI
│   ├── model.py            # baseline CNN, EfficientNetB0, fine-tuning helpers
│   ├── train.py            # training CLI (phase 1 + optional fine-tuning)
│   ├── evaluate.py         # test-set metrics, plots, JSON report
│   ├── predict.py          # Predictor class + CLI
│   └── gradcam.py          # Grad-CAM heatmaps and overlays
├── tests/                  # pytest suite with synthetic fixtures
├── assets/               # README images
├── docs/                 # lab report (PDF)
├── data/ models/ reports/ notebooks/ screenshots/   # each with a README
├── .streamlit/config.toml  # theme + upload limit
├── requirements.txt  requirements-dev.txt  pytest.ini  .env.example  .gitignore  LICENSE
```

## Dataset

**Chest X-Ray Images (Pneumonia)** — 5,856 pediatric (age 1–5) anterior-posterior chest X-rays from
Guangzhou Women and Children's Medical Center, labelled NORMAL or PNEUMONIA (bacterial + viral).

- Kaggle mirror: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>
- Original: Kermany, Zhang, Goldbaum, *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
  Classification*, Mendeley Data v2, doi:10.17632/rscbjbr9sj.2; Kermany et al., *Cell* 172(5):1122–1131, 2018.
- The dataset is **not redistributed** here. Review the license on the source page before use
  (the Mendeley release is listed under CC BY 4.0; verify for your use case).

**Option A – manual (recommended)**: download the archive from Kaggle, extract it and either move
`chest_xray/` into `data/` or point `PNEUMOVISION_DATA_DIR` at it. If the project sits in OneDrive/Dropbox,
keep the dataset (about 2.3 GB download) outside the synced folder.

**Option B – kagglehub**: `python -m src.data_loader --download`. Public datasets often download anonymously;
otherwise configure `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` / `KAGGLE_KEY`). Credentials are never
read from source code.

```bash
python -m src.data_loader --validate            # structure, counts, corrupt/unsupported files
python -m src.data_loader --validate --explore  # + reports/figures/class_distribution.png, sample_images.png
```

Known dataset limitations: single institution, pediatric only, class imbalance (~74% PNEUMONIA in train),
a tiny official validation split, multiple images per patient, and documented label noise. The test split's
class balance differs from train, so accuracy can be misleading.

## Installation

Python 3.10–3.12 is recommended (TensorFlow wheels for 3.13 depend on the TF release).

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

> If your project folder is synced by OneDrive/Dropbox, create the virtual environment outside it
> (e.g. `py -3.12 -m venv $HOME\.venvs\pneumovision`) to avoid syncing ~40k files.

## Training

```bash
# EfficientNetB0, frozen backbone (phase 1)
python -m src.train --model efficientnet --epochs 10

# Phase 1 + fine-tuning (top 40 backbone layers, lr 1e-5, BatchNorm frozen)
python -m src.train --model efficientnet --epochs 10 --fine-tune --fine-tune-epochs 5

# Fine-tune an existing checkpoint only
python -m src.train --model efficientnet --fine-tune-only models/efficientnet_best.keras --fine-tune-epochs 5

# Baseline CNN
python -m src.train --model baseline --epochs 10

# Quick smoke test on a subset (results are NOT representative)
python -m src.train --model efficientnet --epochs 1 --limit-train 256 --limit-val 64
```

Useful flags: `--batch-size`, `--lr`, `--dropout`, `--unfreeze-layers`, `--tune-threshold` (stores the
validation-set Youden-J threshold instead of 0.5), `--skip-integrity`, `--data-dir`.
Outputs: `models/<model>_best.keras`, `models/<model>_metadata.json`, `reports/<model>/history.csv`,
`training_curves.png`, `training_config.json`.

## Evaluation

```bash
python -m src.evaluate --model-path models/efficientnet_best.keras
python -m src.evaluate --model-path models/baseline_best.keras
```

Uses **only** the untouched `test/` split. Writes `reports/<model>/metrics.json`, `confusion_matrix.png`,
`roc_curve.png`, `pr_curve.png` and `predictions.csv`.

**Reading the errors**

- **False positive** – a NORMAL X-ray flagged as PNEUMONIA. Costs: unnecessary follow-up, antibiotics, anxiety.
- **False negative** – a PNEUMONIA X-ray called NORMAL. Usually the more harmful error (missed disease),
  so **sensitivity** should be read alongside **specificity**; accuracy alone hides this trade-off.
  Lowering the threshold raises sensitivity at the cost of more false positives.

## Prediction from the command line

```bash
python -m src.predict path/to/xray.jpeg --gradcam --out reports/gradcam_example.png
```

The reported number is the model's sigmoid output. It is **not calibrated** and must not be read as a
probability of disease.

## Grad-CAM

Grad-CAM takes the gradient of the class score with respect to the last convolutional feature map
(`top_activation`, 7×7×1280 for EfficientNetB0), averages it per channel to get channel weights, and sums
the weighted channels into a coarse map that is ReLU-ed, normalized to [0, 1], upsampled and overlaid. We
differentiate the **pre-sigmoid logit** (`+logit` for PNEUMONIA, `−logit` for NORMAL), which keeps the map
class-discriminative and avoids saturated sigmoid gradients.

Limitations: low resolution; sensitive to the chosen layer; can highlight shortcuts (text markers, borders,
devices); a highlighted region does **not** prove pneumonia is present — it only reflects what this model
responded to.

## Streamlit app

```bash
streamlit run app.py
```

Then open <http://localhost:8501>. Without a checkpoint in `models/`, the Analysis page explains how to train
one and disables prediction.

## Testing

```bash
pytest -q
ruff check .      # optional static check
```

The suite builds the real EfficientNetB0 architecture with random weights (no download) and uses synthetic
images, so it runs offline in ~1–2 minutes on CPU.

## GPU and CPU notes

- Everything runs on CPU. TensorFlow uses a GPU automatically when one is visible
  (`src.utils.device_summary()` logs which device is used).
- **Native Windows**: TensorFlow ≥ 2.11 has no CUDA GPU support. Use WSL2 (`pip install tensorflow[and-cuda]`)
  for GPU training on Windows.
- CPU training of EfficientNetB0 with a frozen backbone takes minutes per epoch on a modern laptop; fine-tuning
  is slower. Reduce `--batch-size` if memory is tight.

## Deployment (Streamlit Community Cloud)

Deployed at **https://pneumovision-saad.streamlit.app** (Python 3.12, branch `main`, `app.py`). Pushes to `main`
redeploy automatically. To deploy your own copy:

1. The repository already contains what the app needs: the checkpoint `models/efficientnet_best.keras` (19 MB)
   with its metadata, the test-set report in `reports/`, and three sample X-rays in `samples/` (CC BY 4.0, see
   `samples/README.md`). Datasets stay git-ignored.
2. On share.streamlit.io choose this repo, branch `main`, file `app.py`, Python 3.12.
3. Dependencies come from `requirements.txt`, which holds runtime packages only (`tensorflow-cpu`,
   `opencv-python-headless`). Training, evaluation and test tools are in `requirements-dev.txt`.
4. The app never downloads the dataset or weights at start-up and degrades gracefully without a model.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No dataset found` | Set `PNEUMOVISION_DATA_DIR` to the folder containing `train/ val/ test/`. |
| `Missing required class folders` | The archive contains a nested `chest_xray/chest_xray`; point to the level that has `train/`. |
| Kaggle download 401/403 | Add `~/.kaggle/kaggle.json` or download manually. |
| EfficientNet weights fail to download | Training logs a warning and falls back to random init (recorded as `pretrained_backbone: false`); restore network access for real transfer learning. |
| `No trained model checkpoint found` in app | Train a model or set `PNEUMOVISION_MODEL_PATH`. |
| `'matplotlib' is not a package` | A file named `matplotlib.py` in the base Python folder is shadowing the library; rename it. |
| TensorFlow install fails | Use Python 3.10–3.12 and a 64-bit interpreter. |
| Out of memory | `--batch-size 16` or `8`. |

## Model limitations

- Not clinically validated; no prospective evaluation or comparison with radiologists.
- Trained on a single pediatric source; unknown generalization to adults, other hospitals, devices or
  populations (distribution shift).
- Labels are noisy; "PNEUMONIA" merges bacterial and viral cases; other pathologies are out of scope.
- Sigmoid scores are uncalibrated; the decision threshold is a design choice, not a clinical cut-off.
- Grad-CAM is a coarse, model-centric explanation, not a localization of disease.

## License considerations

The source code is MIT-licensed (see `LICENSE`). That license **does not** extend to the dataset, the
ImageNet-pretrained EfficientNetB0 weights (distributed by Keras under their own terms) or checkpoints trained
on the dataset. Check each source's terms before redistributing data or trained models.

## Author

**Saad Khazi Ahmed** — Roll No. 23911A66H7
Department of CSE (AI & ML), Vidya Jyothi Institute of Technology, Hyderabad.
Built for the Deep Learning Lab.

## Future improvements

- Probability calibration (temperature scaling on validation) and threshold selection for a target sensitivity.
- External validation on other datasets (e.g. NIH ChestX-ray14, RSNA Pneumonia, CheXpert subsets).
- Test-time augmentation and model ensembling; EfficientNetV2 / ConvNeXt comparisons.
- Additional explanation methods (Grad-CAM++, integrated gradients) and a sanity check (model randomization test).
- Experiment tracking (MLflow / Weights & Biases), Dockerfile and CI.

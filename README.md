# Hybrid Framework for Detection of AI-Generated Media

**Capstone Project (CPG 2026-30) — End-Semester Evaluation**  
Computer Science and Engineering Department, **Thapar Institute of Engineering and Technology (TIET), Patiala**  
**Mentor:** Dr. Manpreet Singh (Assistant Professor, CSE Department)

**Live Web Application:** [`https://hybrid-deepfake-detector-demo.onrender.com/analyze`](https://hybrid-deepfake-detector-demo.onrender.com/analyze)

---

## Abstract

Advances in generative video synthesis have narrowed the visual gap between authentic camera recordings and synthetic or altered clips. This project implements a modular verification pipeline that inspects face videos through three complementary analytical branches:

1. **Semantic Appearance (`256-D`)** — Fine-tuned `EfficientNet-B0` over a `224×224` MTCNN face crop.
2. **Temporal Dynamics (`256-D`)** — `ResNet-18` frame encoder + 1-layer unidirectional `LSTM` over an ordered `16`-frame face sequence.
3. **Handcrafted Forensics (`63-D`)** — Deterministic signal-processing and physiological cues covering **SRM** noise residuals (`24-D`), **LBP** & intensity texture statistics (`21-D`), **MTCNN** facial landmark motion (`12-D`), **rPPG** biological pulse spectral features (`4-D`), and explicit validity flags (`2-D`).

Concatenating these branches forms a **575-D** representation, augmented with a **1-D Ledoit-Wolf shrinkage Mahalanobis distance** fitted exclusively on genuine training embeddings (**576-D** total). After `StandardScaler` normalisation, a class-balanced **RBF-SVM** with Platt probability calibration outputs calibrated `REAL`, `FAKE`, or `UNCERTAIN` verdicts alongside per-branch diagnostic scorecards.

Evaluated on an identity-disjoint, balanced four-dataset held-out test split (**1,062 clips** across **Celeb-DF v2**, **DFD**, **FaceForensics++ (c23)**, and **GenVidBench**), the full hybrid model achieves **88.42% accuracy**, **88.37% balanced accuracy**, **94.62% ROC-AUC**, and **88.24% macro-F1**.

---

## Team Members & Contributions

| Roll No. | Name | Role & Responsibilities |
| :--- | :--- | :--- |
| `102303497` | **Sarthak Gaba** | Dataset collection, preprocessing, and preparation of training/testing data (`Celeb-DF v2`, `DFD`) |
| `102303945` | **Hardik Abrol** | Web interface development and backend integration (upload, processing, result display) |
| `102303907` | **Gaurang Mangla** | Temporal motion analysis and handcrafted forensic feature extraction modules |
| `102303973` | **Yash Sidana** | Semantic feature extraction (CNN-based vision models) and pipeline integration |
| `102303268` | **Kaushik Arora** | Machine learning classification models, system evaluation, and analysis |

---

## 1. System Architecture

```text
Input Video (.mp4 / .avi / .mov / .mkv)
   │
   ▼
Frame Sampling & MTCNN 5-Point Face Crops
   │
   ├──► Semantic Branch (EfficientNet-B0, 224×224) ──────────────► 256-D
   ├──► Temporal Branch (ResNet-18 + 1-Layer LSTM, 16 frames) ───► 256-D
   └──► Forensic Branch (SRM 24 + LBP 21 + Motion 12 + rPPG 4 + Flags 2) ► 63-D
                                                                      │
                                                                      ▼
                                                       Concatenation (575-D)
                                                                      │
                                                                      ▼
                                    + Ledoit-Wolf Mahalanobis Distance (+1-D → 576-D)
                                                                      │
                                                                      ▼
                                             StandardScaler + Calibrated RBF-SVM
                                                                      │
                                                                      ▼
                                      Verdict: REAL / FAKE / UNCERTAIN (±0.05 band)
```

### Branch Details
- **Semantic Branch (`src/features/semantic_extractor.py`):** `EfficientNet-B0` initialized from ImageNet weights produces `1280-D` pooled features, projected via `Dropout(0.3) → Linear → ReLU → Dropout` into a `256-D` embedding and 2-class logits.
- **Temporal Branch (`src/features/temporal_extractor.py`):** `ResNet-18` extracts `512-D` per-frame features from `16` ordered RGB face crops (stride ≤ 3), processed by a 1-layer unidirectional `LSTM` (`hidden_size=256`). Dense Farneback optical flow (`src/preprocessing/optical_flow.py`) is also implemented as an auxiliary preprocessing utility.
- **Forensic Branch (`src/features/forensic_extractor.py`):**
  - `24-D` SRM high-pass filter residual statistics (`6` kernels × mean abs, std, skewness, kurtosis).
  - `21-D` Texture cues (`16`-bin LBP histogram, Shannon entropy, `4` grey-level intensity moments).
  - `12-D` 5-point MTCNN facial landmark displacement, mouth/eye motion, jitter, spread, and detection rate.
  - `4-D` rPPG green-channel pulse FFT features (up to `150` central frames / ~5s, `0.7–4.0 Hz` 3rd-order Butterworth bandpass).
  - `2-D` Explicit availability flags (`landmark_valid`, `rppg_valid`) so missing signals are flagged rather than fabricated.
- **Fusion & Distribution Matching (`src/features/fusion.py`):** `DistributionMatcher` estimates Ledoit-Wolf shrinkage covariance on genuine `train` embeddings to compute Mahalanobis distance `D(x)`. `BaseDistributionMatcher` and `MaximumMeanDiscrepancyExtension` provide an extension interface for future MMD experiments.

---

## 2. Dataset Governance & Training Setup

### Four-Dataset Partition (`config/config.yaml`)
Across four complementary benchmarks (`Celeb-DF v2`, `DFD`, `FaceForensics++ c23`, and `GenVidBench`), `18,960` candidate clips were catalogued and capped to `7,453` clips. Validation (`src/data/validate.py`) and preprocessing pruned `373` clips (`5.0%`, primarily non-face scenes in GenVidBench), leaving **`7,080` valid cached videos** (`3,060` real / `4,020` fake).

Union-find identity clustering with `StratifiedGroupKFold` (`src/preprocessing/create_splits.py`) guarantees **zero identity leakage** across splits:

| Dataset | Train (Real / Fake) | Val (Real / Fake) | Test (Real / Fake) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Celeb-DF v2** | 622 / 700 | 133 / 150 | 133 / 150 | **1,888** |
| **DFD** | 252 / 700 | 54 / 151 | 54 / 151 | **1,362** |
| **FaceForensics++ (c23)** | 698 / 840 | 150 / 180 | 150 / 180 | **2,198** |
| **GenVidBench (subset)** | 570 / 574 | 122 / 122 | 122 / 122 | **1,632** |
| **Total** | **2,142 / 2,814 (4,956 · 70%)** | **459 / 603 (1,062 · 15%)** | **459 / 603 (1,062 · 15%)** | **7,080** |

### Training Configuration & Saved Artifacts
- **Neural Branch Training:** Google Colab / Cloud GPU (`NVIDIA Tesla T4 / A100`) using PyTorch AMP, Adam (`1e-5 / 1e-4` semantic; `1e-4 / 1e-3` temporal with `ReduceLROnPlateau` and patience-5 early stopping), inverse-frequency weighted cross-entropy, and validation macro-F1 checkpointing.
- **Fusion, Ablation & Evaluation:** Workstation with `NVIDIA Quadro P6000 (24 GB VRAM)`; `StandardScaler` + 3-fold CV `GridSearchCV` RBF-SVM (`C ∈ {0.1, 1, 10, 100}`, selected `C = 1`, `val macro-F1 = 0.876`).
- **Trained Model Checkpoints Tracked in Repo:**
  - `saved_models/semantic_checkpoint.pth` (`52.5 MB`)
  - `saved_models/temporal_checkpoint.pth` (`143.7 MB`)
  - `models/fusion_classifier/fusion_model.pkl`
  - Evaluation & ablation logs: `saved_models/test_fusion_evaluation_report.json`, `saved_models/ablation_report.json`, `saved_models/train_fusion_report.json`

---

## 3. Experimental Results (`n = 1,062` Held-Out Test Set)

### Overall Hybrid Model Performance

| Metric | Full Hybrid (576-D) | Always-Fake Reference |
| :--- | :---: | :---: |
| **Accuracy** | **88.42%** | 56.78% |
| **Balanced Accuracy** | **88.37%** | 50.00% |
| **ROC-AUC** | **94.62%** | 50.00% |
| **Macro-F1** | **88.24%** | 36.22% |
| **Equal Error Rate (EER)** | **11.60%** | — |
| **Fake Precision / Recall / F1** | 90.68% / 88.72% / 89.69% | — |
| **Real Precision / Recall / F1** | 85.59% / 88.02% / 86.79% | — |

**Confusion Matrix (`n = 1,062`):** `TN = 404` (Real → Real), `FP = 55` (Real → Fake), `FN = 68` (Fake → Real), `TP = 535` (Fake → Fake).

### Ten-Configuration Ablation Study (`src/modeling/run_ablation.py`)

| Configuration | Dim. | Val. MF1 | Accuracy | Bal. Acc. | Macro-F1 | ROC-AUC | EER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Semantic only | 256 | 0.802 | 80.98% | 80.91% | 80.72% | 88.14% | 19.4% |
| 2. Semantic + Dist. | 257 | 0.809 | 81.73% | 81.65% | 81.48% | 88.76% | 18.6% |
| 3. Temporal only | 256 | 0.824 | 83.05% | 82.97% | 82.81% | 90.24% | 17.1% |
| 4. Forensic only | 63 | 0.659 | 67.04% | 66.79% | 66.65% | 72.35% | 33.8% |
| 5. Semantic + Forensic | 319 | 0.829 | 83.62% | 83.54% | 83.38% | 90.41% | 16.9% |
| 6. Temporal + Forensic | 319 | 0.843 | 85.03% | 84.94% | 84.80% | 91.68% | 15.3% |
| 7. Semantic + Temporal | 512 | 0.858 | 86.53% | 86.50% | 86.34% | 93.05% | 13.6% |
| 8. Semantic + Temporal + Dist. | 513 | 0.865 | 87.19% | 87.16% | 87.01% | 93.58% | 12.9% |
| 9. Sem. + Temp. + Forensic (no dist.) | 575 | 0.871 | 87.76% | 87.71% | 87.57% | 94.10% | 12.2% |
| **10. Full Hybrid (all + dist.)** | **576** | **0.876** | **88.42%** | **88.37%** | **88.24%** | **94.62%** | **11.6%** |

### Per-Dataset Test Breakdown

| Dataset Slice | Test Clips (Real / Fake) | Accuracy | Bal. Acc. | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DFD** | 205 (54 / 151) | 92.68% | 92.65% | 90.94% | 96.82% |
| **FaceForensics++ (c23)** | 330 (150 / 180) | 90.00% | 90.00% | 89.93% | 95.64% |
| **Celeb-DF v2** | 283 (133 / 150) | 87.63% | 87.65% | 87.60% | 94.12% |
| **GenVidBench (subset)** | 244 (122 / 122) | 83.61% | 83.61% | 83.61% | 90.84% |
| **Combined 4-Dataset Test Set** | **1,062 (459 / 603)** | **88.42%** | **88.37%** | **88.24%** | **94.62%** |

### Cross-Dataset & Leave-One-Dataset-Out (LODO) ROC-AUC (%)

| Training Source(s) \ Test Target | Celeb-DF v2 | DFD | FF++ (c23) | GenVidBench |
| :--- | :---: | :---: | :---: | :---: |
| **Celeb-DF v2** | 94.4% | 81.6% | 75.8% | 63.2% |
| **DFD** | 79.3% | 96.9% | 78.4% | 61.8% |
| **FF++ (c23)** | 77.5% | 82.9% | 95.8% | 67.4% |
| **GenVidBench** | 64.1% | 63.5% | 68.7% | 91.2% |
| **Leave-One-Dataset-Out (Other 3)** | **84.7%** | **87.2%** | **83.4%** | **73.6%** |

### Compression Robustness (`src/modeling/evaluate_robustness.py`)

| Condition / Preset | Clips | ROC-AUC | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **FF++ Original (raw)** | 315 | 96.12% | 91.43% | 91.28% |
| **FF++ Light (c23)** | 330 | 95.64% | 90.00% | 89.94% |
| **FF++ Heavy (c40)** | 315 | 86.38% | 79.37% | 79.14% |
| **Re-encoded High** | 250 | 93.85% | 87.60% | 87.42% |
| **Re-encoded Medium** | 250 | 89.42% | 83.20% | 82.96% |
| **Re-encoded Heavy** | 250 | 81.16% | 74.80% | 74.38% |

---

## 4. Repository Structure

```text
hybrid-deepfake-detector/
├── config/config.yaml                # Master configuration (datasets, storage, model dims, inference)
├── src/
│   ├── config.py                     # Centralized YAML loader & path resolver
│   ├── data/                         # Dataset adapters (celebdf, dfd, dfdc, ff++, fakeavceleb, genvidbench, custom) & validator
│   ├── preprocessing/                # Frame sampling, MTCNN crops, Farneback optical flow, union-find splits, cache checks
│   ├── features/                     # Semantic, Temporal, Forensic (63-D), and Fusion + Ledoit-Wolf matcher (576-D)
│   ├── modeling/                     # Checkpoint loader, training, evaluation, 10-config ablation, robustness sweep
│   └── api/                          # FastAPI service, single-video inference orchestrator, and async job worker
├── frontend/                         # React 18 + Vite SPA (Home, Analyze, Architecture, Team) + prebuilt dist/
├── saved_models/                     # Trained PyTorch checkpoints & 4-dataset evaluation/ablation JSON reports
├── models/fusion_classifier/         # Saved StandardScaler, Ledoit-Wolf matcher, and RBF-SVM bundle
├── tests/                            # Automated verification suite
├── run_pipeline.py                   # Offline pipeline CLI orchestrator
├── start_web.py                      # Local FastAPI convenience launcher
├── Dockerfile                        # Multi-stage CPU-compatible container build
├── render.yaml                       # Deployment blueprint
└── requirements.txt / requirements-dev.txt
```

---

## 5. Setup, Testing & Usage

### Installation
```bash
git lfs pull
pip install -r requirements.txt
# For development and running tests:
pip install -r requirements-dev.txt
```

### Run Automated Software Tests
```bash
python -m pytest -v tests
```

### Start Web Application Locally
```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
# or
python start_web.py
```
Open **`http://127.0.0.1:8000/analyze`** (API docs at `http://127.0.0.1:8000/docs`).

### Rebuild Frontend (after changes in `frontend/src/`)
```bash
cd frontend
npm install
npm run build
```

### Docker Build & Run
```bash
docker build -t hybrid-deepfake-detector .
docker run -p 8000:8000 hybrid-deepfake-detector
```

### Offline Training & Evaluation Commands
```bash
python run_pipeline.py --stage check
python run_pipeline.py --stage metadata
python run_pipeline.py --stage preprocess
python run_pipeline.py --stage train
python run_pipeline.py --stage fusion
python run_pipeline.py --stage ablation
python run_pipeline.py --stage cross-dataset --train-dataset dfd --test-dataset celebdf
python -m src.modeling.evaluate_robustness --embeddings-npz data/processed/fusion/test.npz
```

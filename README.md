# ICU Sepsis Early Warning System

An end-to-end machine learning pipeline for early detection of sepsis in Intensive Care Unit (ICU) patients, modeled after the PhysioNet Computing in Cardiology Challenge 2019 (`.psv` time-series clinical records).

**Live Demo:** [Streamlit App](https://g5ybnbb8esyqzoe7jrwwcs.streamlit.app/)  
**Source Code:** [GitHub Repository](https://github.com/BataSocko/sepsis-early-warning-mlops)  
**Container Registry:** [Docker Hub (`cile1967`)](https://docker.com)

![Demo Preview](assets/demo.gif)

---

## System Architecture

1. **Data Ingestion (`src/data_loader.py`):** Loads pipe-separated PhysioNet `.psv` patient files and includes a synthetic clinical time-series generator as a fallback.
2. **Leak-Free Feature Engineering (`src/features.py`):**
   - Causal forward-filling (`ffill`) grouped by `PatientID` to prevent look-ahead leakage.
   - Domain-specific clinical features: Shock Index (`HR / SBP`), Pulse Pressure, 6-hour rolling averages, and 3-hour physiological deltas.
   - Patient-level train/test splitting via `GroupShuffleSplit` so individual patient records never overlap between sets.
3. **Experiment Tracking & Evaluation (`src/train.py`, `src/evaluate.py`):**
   - Logs hyperparameters, model artifacts, and evaluation metrics to a local SQLite-backed MLflow store (`mlruns.db`).
   - Evaluates models using metrics suited for imbalanced clinical data: `AUROC`, `PR-AUC`, `Sensitivity (Recall)`, `Precision (PPV)`, and `F1-Score`.
4. **Model Explainability (`SHAP`):** Computes feature-level SHAP values for every prediction to show which vitals or lab results drive the risk score.
5. **Inference API (`src/api.py`):** FastAPI service exposing `/health`, `/predict`, and `/predict-psv` endpoints.
6. **Interactive Dashboard (`app/streamlit_app.py`):** Streamlit application supporting real-time vital sign simulation, `.psv` file uploads, and drift monitoring.
7. **Testing & CI/CD (`tests/`, `.github/workflows/ci.yml`):** Automated Ruff linting and Pytest suites verifying API contracts and ensuring zero future-to-past data leakage.
8. **Containerization (`Dockerfile`, `docker-compose.yml`):** Multi-container setup for running the FastAPI backend and Streamlit frontend together.

---

## Project Structure

```text
sepsis-early-warning-mlops/
├── .github/workflows/       # CI/CD pipeline (Ruff linting & Pytest)
├── app/
│   └── streamlit_app.py     # Interactive clinical dashboard & simulator
├── assets/
│   └── demo.gif             # Application preview animation
├── data/                    # Sample .psv records and raw data directory
├── models/                  # Serialized LightGBM artifacts & baseline metrics
├── scripts/                 # Helper scripts for data preparation and utilities
├── src/
│   ├── api.py               # FastAPI inference microservice
│   ├── data_loader.py       # PhysioNet .psv loader & synthetic fallback
│   ├── evaluate.py          # Threshold tuning & clinical evaluation metrics
│   ├── features.py          # Causal time-series feature engineering
│   └── train.py             # LightGBM training & MLflow logging
├── tests/                   # Unit, API contract, and data-leakage tests
├── docker-compose.yml       # Multi-container orchestration
├── Dockerfile               # Container image definition
├── pyproject.toml           # Ruff and Pytest configuration
└── requirements.txt         # Python dependencies
```

---

## Dashboard Overview

* **Tab 1 – Patient Simulator:** Adjust heart rate, lactate, MAP, WBC, and temperature in real time to see updated sepsis risk probabilities and SHAP feature attributions.
* **Tab 2 – PhysioNet `.psv` Analyzer:** Upload custom `.psv` records or select curated ICU patient stays to inspect hour-by-hour risk trajectories and peak-risk clinical drivers.
* **Tab 3 – MLOps & Drift Monitoring:** Monitor ICU population shifts using the Population Stability Index (PSI), adjust decision thresholds (Sensitivity vs. Alarm Fatigue), and inspect baseline evaluation metrics (`AUROC` and `PR-AUC`).

---

## Tech Stack

* **Modeling & Explainability:** LightGBM, SHAP
* **Experiment Tracking:** MLflow (SQLite backend)
* **Serving & Frontend:** FastAPI, Streamlit
* **Testing & Code Quality:** Pytest, Ruff, GitHub Actions
* **Deployment:** Docker, Docker Compose

---

## Experiment Tracking (MLflow)

Training runs, parameters, and clinical metrics (`auroc`, `pr_auc`, `recall`) are tracked locally in `mlruns.db`.

### 1. Run Training with Custom Parameters
```bash
python src/train.py --n-estimators 150 --learning-rate 0.05 --max-depth 6
```

### 2. Launch the MLflow UI
Start the local tracking server to compare runs, inspect artifacts, and visualize metric trade-offs:
```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000
```
Open `http://127.0.0.1:5000` in your browser to view the experiments.

---

## Quickstart

### Option 1: Docker Compose

Pre-built images are published under [Docker Hub (`cile1967`)](https://docker.com). To clone and run the services locally:

```bash
git clone https://github.com/BataSocko/sepsis-early-warning-mlops.git
cd sepsis-early-warning-mlops
docker compose up --build
```
* **Streamlit UI:** `http://localhost:8501`
* **FastAPI Swagger Docs:** `http://localhost:8000/docs`

### Option 2: Local Python 3.12 Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
pytest -v
streamlit run app/streamlit_app.py
```


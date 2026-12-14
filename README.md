# 🩺 ICU Sepsis Early Warning System (End-to-End MLOps)

# 🏥 Sepsis Early Warning System (MLOps)

🔴 **Live Demo (Streamlit App):** [Test the Live App](https://github.com/BataSocko/sepsis-early-warning-mlops)  
💻 **GitHub Repository:** [View Source Code](https://https://github.com/BataSocko/sepsis-early-warning-mlops)


[![CI Pipeline](https://github.com)](https://github.com)
[![Python 3.12](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Streamlit](https://shields.io)](https://streamlit.io)

An end-to-end, production-ready **Machine Learning & MLOps system** for early detection of sepsis in Intensive Care Unit (ICU) patients, modeled after the **PhysioNet Computing in Cardiology Challenge 2019** (`.psv` time-series clinical records).

---

## 🏗️ System Architecture & MLOps Practices

1. **Data Ingestion (`src/data_loader.py`):** Native support for pipe-separated PhysioNet `.psv` patient files with an automatic realistic clinical time-series generator fallback.
2. **Leak-Free Temporal Feature Engineering (`src/features.py`):**
   - Strictly causal forward-filling (`ffill`) grouped by `PatientID` (zero look-ahead leakage).
   - Clinical domain features: **Shock Index** (`HR / SBP`), **Pulse Pressure**, 6-hour rolling averages, and 3-hour physiological deltas.
   - Patient-level splitting via `GroupShuffleSplit` so no patient ever spans both train and test sets.
3. **Experiment Tracking & Clinical Evaluation (`src/train.py`, `src/evaluate.py`):**
   - Tracked with **MLflow** (hyperparameters, artifacts, and metrics).
   - Evaluated using class-imbalance-aware clinical metrics: **AUPRC**, **AUROC**, **Sensitivity (Recall)**, **Precision (PPV)**, and **F1-Score**.
4. **Explainable AI (`SHAP`):** Every prediction returns feature-level SHAP impact values explaining *why* a patient's sepsis risk increased or decreased.
5. **Low-Latency Microservice (`src/api.py`):** **FastAPI** service exposing `/health`, `/predict`, and `/predict-psv` endpoints.
6. **Interactive Recruiter Demo (`app/streamlit_app.py`):** Live **Streamlit** web app supporting real-time vital sign simulation and `.psv` file uploads with trajectory plots and SHAP explanations.
7. **Automated Testing & CI/CD (`tests/`, `.github/workflows/ci.yml`):** Automated **Ruff** linting and **Pytest** suites verifying API contracts and proving zero future-to-past data leakage.
8. **Containerization (`Dockerfile`, `docker-compose.yml`):** One-command multi-service deployment for both FastAPI and Streamlit.

--------------

## 🚀 Quickstart (Local & Docker)

### Option 1: Docker Compose (Recommended)
```bash
docker compose up --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`

### Option 2: Local Python 3.12 Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
pytest -v
streamlit run app/streamlit_app.py
```

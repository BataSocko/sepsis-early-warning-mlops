from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
SAMPLE_PSV_PATH = ROOT_DIR / "data" / "sample_recruiter_patient.psv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "sepsis_lgbm.joblib"
FEATURES_PATH = MODELS_DIR / "feature_names.joblib"
MLFLOW_TRACKING_URI = f"file://{ROOT_DIR / 'mlruns'}"
EXPERIMENT_NAME = "sepsis-early-warning"


VITAL_COLS = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
]

LAB_COLS = [
    "Lactate",
    "WBC",
    "Creatinine",
    "Platelets",
]

DEMO_COLS = [
    "Age",
    "Gender",
    "ICULOS",
]

FEATURE_RAW_COLS = VITAL_COLS + LAB_COLS + DEMO_COLS
TARGET_COL = "SepsisLabel"
PATIENT_ID_COL = "PatientID"
RANDOM_SEED = 42

import numpy as np
import pandas as pd

from src.config import LAB_COLS, PATIENT_ID_COL, VITAL_COLS


def build_features(df: pd.DataFrame, is_single_patient: bool = False) -> pd.DataFrame:
    data = df.copy()

    if is_single_patient or PATIENT_ID_COL not in data.columns:
        data[PATIENT_ID_COL] = "single_patient"

    if "ICULOS" in data.columns:
        data = data.sort_values([PATIENT_ID_COL, "ICULOS"]).reset_index(drop=True)

    cols_to_ffill = VITAL_COLS + LAB_COLS
    data[cols_to_ffill] = data.groupby(PATIENT_ID_COL)[cols_to_ffill].ffill()

    clinical_defaults = {
        "HR": 80.0,
        "O2Sat": 97.0,
        "Temp": 36.8,
        "SBP": 120.0,
        "MAP": 85.0,
        "DBP": 75.0,
        "Resp": 16.0,
        "Lactate": 1.3,
        "WBC": 8.5,
        "Creatinine": 0.9,
        "Platelets": 230.0,
        "Age": 60.0,
        "Gender": 0.0,
        "ICULOS": 1.0,
    }
    for col, default_val in clinical_defaults.items():
        if col in data.columns:
            data[col] = data[col].fillna(default_val)

    data["Shock_Index"] = data["HR"] / np.maximum(data["SBP"], 40.0)

    data["Pulse_Pressure"] = data["SBP"] - data["DBP"]

    key_dynamic_cols = [
        "HR",
        "Temp",
        "SBP",
        "MAP",
        "Resp",
        "Lactate",
        "Shock_Index",
    ]
    for col in key_dynamic_cols:
        data[f"{col}_roll6_mean"] = (
            data.groupby(PATIENT_ID_COL)[col]
            .rolling(window=6, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

        data[f"{col}_diff3"] = data.groupby(PATIENT_ID_COL)[col].diff(periods=3).fillna(0.0)

    feature_cols = [c for c in data.columns if c not in [PATIENT_ID_COL, "SepsisLabel"]]
    return data[feature_cols]

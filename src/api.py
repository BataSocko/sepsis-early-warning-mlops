import io

import joblib
import numpy as np
import pandas as pd
import shap
from config import FEATURES_PATH, MODEL_PATH
from fastapi import FastAPI, File, HTTPException, UploadFile
from features import build_features
from pydantic import BaseModel, Field
from train import train_pipeline

app = FastAPI(
    title="Sepsis Early Warning API",
    description="Real-time ICU Sepsis Risk Prediction & SHAP Explainability Service",
    version="1.0.0",
)


class PatientHourInput(BaseModel):
    HR: float = Field(85.0, description="Heart Rate (bpm)")
    O2Sat: float = Field(97.0, description="Oxygen Saturation (%)")
    Temp: float = Field(37.0, description="Body Temperature (°C)")
    SBP: float = Field(118.0, description="Systolic Blood Pressure (mmHg)")
    MAP: float = Field(82.0, description="Mean Arterial Pressure (mmHg)")
    DBP: float = Field(72.0, description="Diastolic Blood Pressure (mmHg)")
    Resp: float = Field(18.0, description="Respiration Rate (breaths/min)")
    Lactate: float = Field(1.4, description="Blood Lactate (mmol/L)")
    WBC: float = Field(9.0, description="White Blood Cell Count")
    Creatinine: float = Field(1.0, description="Creatinine (mg/dL)")
    Platelets: float = Field(220.0, description="Platelets count")
    Age: float = Field(62.0, description="Patient Age (years)")
    Gender: int = Field(1, description="Gender (0 or 1)")
    ICULOS: int = Field(12, description="ICU Length of Stay (hours)")


def get_model_and_explainer():
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        train_pipeline()
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer


def extract_top_shap_factors(explainer, X_row: pd.DataFrame, top_n: int = 5) -> list[dict]:
    shap_vals = explainer.shap_values(X_row)
    if isinstance(shap_vals, list):
        vals = shap_vals[1][0]
    else:
        vals = shap_vals[0]

    contributions = []
    for feat, val, raw_v in zip(X_row.columns, vals, X_row.iloc[0].values):
        contributions.append(
            {
                "feature": str(feat),
                "feature_value": round(float(raw_v), 3),
                "shap_impact": round(float(val), 4),
            }
        )

    contributions.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
    return contributions[:top_n]


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict_single(payload: PatientHourInput):
    model, feature_names, explainer = get_model_and_explainer()
    input_df = pd.DataFrame([payload.model_dump()])
    X_feat = build_features(input_df, is_single_patient=True)
    for col in feature_names:
        if col not in X_feat.columns:
            X_feat[col] = 0.0
    X_feat = X_feat[feature_names]

    prob = float(model.predict_proba(X_feat)[0, 1])
    risk_level = "HIGH" if prob >= 0.6 else ("MODERATE" if prob >= 0.35 else "LOW")
    top_factors = extract_top_shap_factors(explainer, X_feat, top_n=6)

    return {
        "sepsis_probability": round(prob, 4),
        "risk_level": risk_level,
        "alert": prob >= 0.5,
        "shap_explanation": top_factors,
    }


@app.post("/predict-psv")
async def predict_psv_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".psv"):
        raise HTTPException(
            status_code=400, detail="Only .psv (pipe-separated) files are supported."
        )

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), sep="|")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .psv file format: {exc}")

    model, feature_names, explainer = get_model_and_explainer()
    X_feat = build_features(df, is_single_patient=True)

    for col in feature_names:
        if col not in X_feat.columns:
            X_feat[col] = 0.0
    X_feat = X_feat[feature_names]

    probs = model.predict_proba(X_feat)[:, 1]
    peak_idx = int(np.argmax(probs))
    peak_prob = float(probs[peak_idx])
    top_factors = extract_top_shap_factors(explainer, X_feat.iloc[[peak_idx]], top_n=6)

    return {
        "total_hours": len(probs),
        "peak_risk_hour": int(df["ICULOS"].iloc[peak_idx])
        if "ICULOS" in df.columns
        else peak_idx + 1,
        "peak_sepsis_probability": round(peak_prob, 4),
        "alert_triggered": peak_prob >= 0.5,
        "hourly_probabilities": [round(float(p), 4) for p in probs],
        "peak_hour_shap": top_factors,
    }

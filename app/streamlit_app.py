from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.features import build_features  # noqa: E402

st.set_page_config(
    page_title="ICU Sepsis Early Warning System",
    page_icon="🏥",
    layout="wide",
)

MODEL_PATH = PROJECT_ROOT / "models" / "sepsis_lgbm.joblib"
FEATURES_PATH = PROJECT_ROOT / "models" / "feature_names.joblib"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_for_streamlit"

PHYSIONET_RAW_COLS = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
]


@st.cache_resource
def load_model_and_explainer():
    """Load the trained LightGBM model, feature list, and SHAP TreeExplainer."""
    if not MODEL_PATH.exists():
        return None, None, None
    artifact = joblib.load(MODEL_PATH)
    model = artifact.get("model") if isinstance(artifact, dict) else artifact
    if FEATURES_PATH.exists():
        feature_names = joblib.load(FEATURES_PATH)
    elif isinstance(artifact, dict):
        feature_names = artifact.get("feature_names")
    else:
        feature_names = getattr(model, "feature_name_", None)
    explainer = shap.TreeExplainer(model)
    return model, explainer, feature_names


def prepare_raw_patient_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing PhysioNet raw columns and Patient_ID before build_features."""
    prepared = df.copy()
    if "Patient_ID" not in prepared.columns:
        prepared["Patient_ID"] = "sim_patient_1"
    for col in PHYSIONET_RAW_COLS:
        if col not in prepared.columns:
            prepared[col] = np.nan
    return prepared


def align_features(df: pd.DataFrame, feature_names: list[str] | None) -> pd.DataFrame:
    """Ensure DataFrame contains all expected model columns in exact order."""
    if not feature_names:
        return df
    aligned = df.copy()
    for col in feature_names:
        if col not in aligned.columns:
            aligned[col] = 0.0
    return aligned[feature_names]


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between baseline and live data."""
    breakpoints = np.linspace(0, 100, buckets + 1)
    bins = np.percentile(expected, breakpoints)
    bins[0] = -np.inf
    bins[-1] = np.inf

    expected_counts = np.histogram(expected, bins=bins)[0]
    actual_counts = np.histogram(actual, bins=bins)[0]

    expected_percents = np.where(expected_counts == 0, 1e-4, expected_counts / len(expected))
    actual_percents = np.where(actual_counts == 0, 1e-4, actual_counts / len(actual))

    psi_values = (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    return float(np.sum(psi_values))


def render_patient_analysis(
    df: pd.DataFrame,
    model,
    explainer,
    feature_names: list[str] | None,
) -> None:
    """Run feature engineering, predict sepsis risk over time, and plot SHAP values."""
    features_df = build_features(prepare_raw_patient_df(df))
    X = align_features(features_df, feature_names)
    probs = model.predict_proba(X)[:, 1]

    hours = (
        df["ICULOS"].reset_index(drop=True)
        if "ICULOS" in df.columns
        else pd.Series(range(1, len(df) + 1))
    )

    max_risk = float(np.max(probs))
    latest_risk = float(probs[-1])

    m1, m2, m3 = st.columns(3)
    m1.metric("Latest Sepsis Risk", f"{latest_risk * 100:.1f}%")
    m2.metric("Peak ICU Risk", f"{max_risk * 100:.1f}%")
    m3.metric("ICU Stay Duration", f"{int(hours.iloc[-1])} hrs")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=probs * 100,
            mode="lines+markers",
            name="Sepsis Probability (%)",
            line=dict(color="#E74C3C", width=3),
            marker=dict(size=7),
        )
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#F39C12",
        annotation_text="Clinical Alert Threshold (50%)",
    )
    fig.update_layout(
        title="Hourly Sepsis Risk Trajectory",
        xaxis_title="Hours in ICU (ICULOS)",
        yaxis_title="Predicted Risk (%)",
        yaxis=dict(range=[0, 105]),
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)

    selected_idx = st.slider(
        "Select ICU Hour to Inspect Feature Contributions (SHAP)",
        min_value=0,
        max_value=len(X) - 1,
        value=len(X) - 1,
    )

    shap_values = explainer.shap_values(X.iloc[[selected_idx]])
    sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

    shap_df = (
        pd.DataFrame({"Feature": X.columns, "SHAP Value": sv})
        .assign(Abs=lambda d: d["SHAP Value"].abs())
        .sort_values("Abs", ascending=True)
        .tail(10)
    )

    colors = ["#E74C3C" if val > 0 else "#2E86C1" for val in shap_df["SHAP Value"]]
    fig_shap = go.Figure(
        go.Bar(
            x=shap_df["SHAP Value"],
            y=shap_df["Feature"],
            orientation="h",
            marker_color=colors,
        )
    )
    fig_shap.update_layout(
        title=f"Top 10 Clinical Drivers at ICU Hour {int(hours.iloc[selected_idx])}",
        xaxis_title="SHAP Impact (Red = Increases Risk, Blue = Decreases Risk)",
        height=360,
    )
    st.plotly_chart(fig_shap, use_container_width=True)


st.title("🏥 ICU Sepsis Early Warning System")
st.caption("End-to-End Clinical MLOps Pipeline | LightGBM + SHAP + Drift Monitoring")

model, explainer, feature_names = load_model_and_explainer()
if model is None:
    st.error(
        "Model file not found at `models/sepsis_lgbm.joblib`. "
        "Please run the training pipeline first."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(
    [
        "🎛️ Interactive Patient Simulator (Manual Input)",
        "📂 Upload / Select PhysioNet .psv Patient Record",
        "📉 MLOps Drift & Monitoring (Recruiter View)",
    ]
)

with tab1:
    st.subheader("Interactive Clinical What-If Simulator")
    st.markdown("Adjust vital signs and lab values to observe real-time sepsis risk.")

    c1, c2, c3 = st.columns(3)
    with c1:
        hr = st.slider("Heart Rate (HR, bpm)", 40, 180, 88)
        o2sat = st.slider("Oxygen Saturation (O2Sat, %)", 70, 100, 97)
        temp = st.slider("Temperature (Temp, °C)", 34.0, 41.5, 37.0, 0.1)
    with c2:
        sbp = st.slider("Systolic BP (SBP, mmHg)", 60, 200, 118)
        map_val = st.slider("Mean Arterial Pressure (MAP, mmHg)", 40, 150, 82)
        resp = st.slider("Respiration Rate (Resp, breaths/min)", 8, 45, 18)
    with c3:
        lactate = st.slider("Lactate (mmol/L)", 0.5, 12.0, 1.4, 0.1)
        wbc = st.slider("White Blood Cells (WBC, 10^3/µL)", 1.0, 40.0, 9.5, 0.5)
        age = st.slider("Patient Age (years)", 18, 95, 62)

    manual_raw = pd.DataFrame(
        [
            {
                "HR": float(hr),
                "O2Sat": float(o2sat),
                "Temp": float(temp),
                "SBP": float(sbp),
                "MAP": float(map_val),
                "Resp": float(resp),
                "Lactate": float(lactate),
                "WBC": float(wbc),
                "Age": float(age),
                "ICULOS": 12.0,
            }
        ]
    )

    manual_features = build_features(prepare_raw_patient_df(manual_raw))
    X_manual = align_features(manual_features, feature_names)
    pred_prob = float(model.predict_proba(X_manual)[0, 1])

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("Predicted Sepsis Probability", f"{pred_prob * 100:.1f}%")
    with res_col2:
        if pred_prob < 0.25:
            st.success("🟢 Low Risk: Vital signs within stable clinical range.")
        elif pred_prob < 0.50:
            st.warning("🟡 Moderate Risk: Elevated markers detected, monitor closely.")
        else:
            st.error("🔴 High Risk: Immediate clinical evaluation recommended.")

with tab2:
    st.subheader("Analyze ICU Patient Time-Series (.psv)")
    source_mode = st.radio(
        "Choose Data Source:",
        options=["Curated ICU Sample Patients", "Upload Custom .psv File"],
        horizontal=True,
    )

    patient_df = None
    if source_mode == "Curated ICU Sample Patients":
        sample_files = sorted(SAMPLE_DIR.glob("*.psv")) if SAMPLE_DIR.exists() else []
        if not sample_files:
            st.warning(f"No sample `.psv` files found in `{SAMPLE_DIR}`.")
        else:
            selected_file = st.selectbox(
                "Select a Curated Patient Record:",
                options=sample_files,
                format_func=lambda p: p.name,
            )
            patient_df = pd.read_csv(selected_file, sep="|")
            st.download_button(
                label="⬇️ Download Selected .psv File",
                data=selected_file.read_bytes(),
                file_name=selected_file.name,
                mime="text/plain",
            )
    else:
        uploaded_file = st.file_uploader("Upload PhysioNet .psv file", type=["psv"])
        if uploaded_file is not None:
            patient_df = pd.read_csv(uploaded_file, sep="|")

    if patient_df is not None:
        render_patient_analysis(patient_df, model, explainer, feature_names)

with tab3:
    st.subheader("📉 MLOps Data Drift & Model Monitoring")
    st.markdown(
        "Simulate incoming ICU patient population shifts to see how the MLOps pipeline "
        "monitors feature stability using the **Population Stability Index (PSI)**."
    )

    ctrl_col, status_col = st.columns([1, 1])

    with ctrl_col:
        selected_vital = st.selectbox(
            "Select Clinical Feature to Monitor:",
            options=["HR (Heart Rate)", "Lactate", "Resp (Respiration Rate)"],
        )
        drift_shift = st.slider(
            "Simulate Distribution Shift (New Patient Cohort / Sensor Drift):",
            min_value=0.0,
            max_value=2.5,
            value=0.0,
            step=0.1,
            help=(
                "0.0 = No shift (Healthy). "
                "Increase slider to test Warning and Critical Drift alerts."
            ),
        )

    rng = np.random.default_rng(42)
    vital_configs = {
        "HR (Heart Rate)": (84.0, 16.0, "bpm"),
        "Lactate": (1.8, 0.9, "mmol/L"),
        "Resp (Respiration Rate)": (19.0, 4.5, "breaths/min"),
    }
    mean_val, std_val, unit = vital_configs[selected_vital]

    baseline_dist = rng.normal(loc=mean_val, scale=std_val, size=2000)
    live_dist = rng.normal(
        loc=mean_val + (drift_shift * std_val),
        scale=std_val * (1.0 + drift_shift * 0.15),
        size=2000,
    )

    psi_score = calculate_psi(baseline_dist, live_dist)

    with status_col:
        st.metric(label=f"PSI Score — {selected_vital}", value=f"{psi_score:.3f}")

        if psi_score < 0.1:
            st.success("🟢 Healthy (PSI < 0.1): Nema drifta, model radi pouzdano.")
        elif psi_score <= 0.25:
            st.warning("🟡 Warning (PSI 0.1 – 0.25): Blago odstupanje, pratiti situaciju.")
        else:
            st.error("🔴 Critical Drift (PSI > 0.25): Potreban hitan retraining modela!")

    live_color = "#2ECC71" if psi_score < 0.1 else ("#F39C12" if psi_score <= 0.25 else "#E74C3C")

    fig_drift = go.Figure()
    fig_drift.add_trace(
        go.Histogram(
            x=baseline_dist,
            name="Training Baseline (PhysioNet)",
            opacity=0.65,
            marker_color="#2E86C1",
            histnorm="probability density",
        )
    )
    fig_drift.add_trace(
        go.Histogram(
            x=live_dist,
            name="Live Production Stream",
            opacity=0.65,
            marker_color=live_color,
            histnorm="probability density",
        )
    )
    fig_drift.update_layout(
        barmode="overlay",
        title=f"Training vs. Production Distribution: {selected_vital} ({unit})",
        xaxis_title=f"{selected_vital} ({unit})",
        yaxis_title="Probability Density",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
    )
    st.plotly_chart(fig_drift, use_container_width=True)

    if psi_score > 0.25:
        st.divider()
        st.markdown("### 🚨 Automated MLOps Action")
        if st.button("🔄 Trigger Automated Retraining Pipeline (MLflow + GitHub Actions)"):
            with st.spinner("Dispatching retraining job and logging drift report to MLflow..."):
                time.sleep(1.5)
            st.toast("Retraining pipeline triggered!", icon="✅")
            st.info(
                "Pipeline Status: New candidate LightGBM model queued for training "
                "and validation on the latest ICU cohort."
            )

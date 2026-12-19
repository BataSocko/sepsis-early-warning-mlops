import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from src.config import FEATURES_PATH, MODEL_PATH, SAMPLE_PSV_PATH  # noqa: E402
from src.data_loader import ensure_data_available  # noqa: E402
from src.drift_ui import render_drift_tab  # noqa: E402
from src.features import build_features  # noqa: E402
from src.train import train_pipeline  # noqa: E402

SAMPLE_DIR = ROOT_DIR / "data" / "sample_for_streamlit"

st.set_page_config(
    page_title="Sepsis Early Warning AI | MLOps Portfolio",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    ensure_data_available()
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        with st.spinner("Training LightGBM Sepsis model on clinical .psv data..."):
            train_pipeline()
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer


def align_features(df: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        missing_df = pd.DataFrame(0.0, index=df.index, columns=missing_cols)
        df = pd.concat([df, missing_df], axis=1)
    return df[expected_cols]


def plot_shap_bar(explainer, x_row: pd.DataFrame, title: str):
    shap_vals = explainer.shap_values(x_row)
    vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    shap_df = pd.DataFrame(
        {
            "Feature": x_row.columns,
            "SHAP Impact": vals,
            "Value": x_row.iloc[0].values,
        }
    )
    shap_df["AbsImpact"] = shap_df["SHAP Impact"].abs()
    shap_df = shap_df.sort_values("AbsImpact", ascending=True).tail(8)
    shap_df["Direction"] = np.where(
        shap_df["SHAP Impact"] >= 0,
        "Increases Sepsis Risk (+)",
        "Decreases Risk (-)",
    )
    fig = px.bar(
        shap_df,
        x="SHAP Impact",
        y="Feature",
        color="Direction",
        orientation="h",
        text=shap_df["Value"].round(2),
        color_discrete_map={
            "Increases Sepsis Risk (+)": "#EF553B",
            "Decreases Risk (-)": "#636EFA",
        },
        title=title,
    )
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
    return fig


model, feature_names, explainer = load_artifacts()

st.title("🩺 ICU Sepsis Early Warning System (End-to-End MLOps)")
st.markdown(
    "Real-time clinical decision support powered by **LightGBM**, "
    "**SHAP Explainability**, and leak-free temporal feature engineering "
    "on **PhysioNet 2019 `.psv`** data."
)

tab1, tab2, tab3 = st.tabs(
    [
        "🎛️ Interactive Patient Simulator (Manual Input)",
        "📂 Upload / Select PhysioNet .psv Patient Record",
        "📉 MLOps Drift & Monitoring (Recruiter View)",
    ]
)

with tab1:
    st.subheader("Adjust Patient Vital Signs & Lab Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        hr = st.slider("Heart Rate (HR - bpm)", 40, 180, 118)
        temp = st.slider("Temperature (°C)", 35.0, 41.5, 38.7, 0.1)
        resp = st.slider("Respiration Rate (breaths/min)", 8, 45, 25)
        o2sat = st.slider("Oxygen Saturation (O2Sat %)", 75, 100, 93)
    with col2:
        sbp = st.slider("Systolic BP (SBP mmHg)", 60, 200, 92)
        dbp = st.slider("Diastolic BP (DBP mmHg)", 30, 130, 58)
        map_val = round((sbp + 2 * dbp) / 3.0, 1)
        st.metric("Calculated MAP (mmHg)", f"{map_val}")
        iculos = st.slider("ICU Length of Stay (hours)", 1, 72, 18)
    with col3:
        lactate = st.slider("Lactate (mmol/L)", 0.5, 10.0, 3.4, 0.1)
        wbc = st.slider("White Blood Cells (WBC)", 1.0, 35.0, 16.5, 0.5)
        platelets = st.slider("Platelets", 20, 500, 135)
        age = st.slider("Age (years)", 18, 95, 68)

    manual_df = pd.DataFrame(
        [
            {
                "HR": hr,
                "O2Sat": o2sat,
                "Temp": temp,
                "SBP": sbp,
                "MAP": map_val,
                "DBP": dbp,
                "Resp": resp,
                "Lactate": lactate,
                "WBC": wbc,
                "Creatinine": 1.3,
                "Platelets": platelets,
                "Age": age,
                "Gender": 1,
                "ICULOS": iculos,
            }
        ]
    )
    x_manual = align_features(
        build_features(manual_df, is_single_patient=True),
        feature_names,
    )
    prob = float(model.predict_proba(x_manual)[0, 1])

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("Predicted Sepsis Risk", f"{prob * 100:.1f}%")
        if prob >= 0.5:
            st.error("🚨 HIGH SEPSIS ALERT: Immediate clinical evaluation recommended.")
        elif prob >= 0.3:
            st.warning("⚠️ MODERATE RISK: Increase monitoring frequency.")
        else:
            st.success("✅ LOW RISK: Vital trends within stable bounds.")
    with res_col2:
        fig_shap = plot_shap_bar(
            explainer,
            x_manual,
            "SHAP Feature Impact on Current Prediction",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

with tab2:
    st.subheader("Time-Series Analysis on PhysioNet 2019 .psv Files")
    st.write(
        "Select one of the **8 curated ICU patient records** (3 Sepsis, 5 Healthy) "
        "or upload your own `.psv` file."
    )

    sample_files = sorted(SAMPLE_DIR.glob("*.psv")) if SAMPLE_DIR.exists() else []
    if not sample_files and SAMPLE_PSV_PATH.exists():
        sample_files = [SAMPLE_PSV_PATH]

    dl_col, up_col = st.columns([1, 1])
    with dl_col:
        selected_sample = st.selectbox(
            "Select built-in patient record:",
            options=sample_files,
            format_func=lambda p: p.name,
        )
        if selected_sample is not None:
            st.download_button(
                label=f"⬇️ Download {selected_sample.name}",
                data=selected_sample.read_bytes(),
                file_name=selected_sample.name,
                mime="text/plain",
            )

    with up_col:
        uploaded_file = st.file_uploader(
            "Or upload a custom .psv file (pipe-separated):",
            type=["psv"],
        )

    patient_df = None
    if uploaded_file is not None:
        patient_df = pd.read_csv(uploaded_file, sep="|")
    elif selected_sample is not None:
        patient_df = pd.read_csv(selected_sample, sep="|")

    if patient_df is not None:
        x_psv = align_features(
            build_features(patient_df, is_single_patient=True),
            feature_names,
        )

        probs = model.predict_proba(x_psv)[:, 1]
        hours = (
            patient_df["ICULOS"]
            if "ICULOS" in patient_df.columns
            else pd.Series(np.arange(1, len(probs) + 1))
        )
        peak_idx = int(np.argmax(probs))

        m1, m2, m3 = st.columns(3)
        m1.metric("ICU Stay Duration", f"{len(probs)} hours")
        m2.metric("Peak Sepsis Probability", f"{probs[peak_idx] * 100:.1f}%")
        m3.metric(
            "Peak Risk Hour (ICULOS)",
            f"Hour {int(hours.iloc[peak_idx])}",
        )

        fig_timeline = go.Figure()
        fig_timeline.add_trace(
            go.Scatter(
                x=hours,
                y=probs * 100,
                mode="lines+markers",
                name="Sepsis Risk (%)",
                line=dict(color="#EF553B", width=3),
            )
        )
        fig_timeline.add_hline(
            y=50,
            line_dash="dash",
            line_color="orange",
            annotation_text="Clinical Alert Threshold (50%)",
        )
        fig_timeline.update_layout(
            title="Hourly Sepsis Risk Trajectory Across ICU Stay",
            xaxis_title="ICU Length of Stay (Hours)",
            yaxis_title="Sepsis Probability (%)",
            yaxis_range=(0, 100),
            height=350,
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

        fig_peak_shap = plot_shap_bar(
            explainer,
            x_psv.iloc[[peak_idx]],
            f"SHAP Explanation at Peak Risk (Hour {int(hours.iloc[peak_idx])})",
        )
        st.plotly_chart(fig_peak_shap, use_container_width=True)

with tab3:
    render_drift_tab(SAMPLE_DIR, SAMPLE_PSV_PATH)

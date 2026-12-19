from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.drift import (
    detect_data_drift,
    get_concept_drift_metrics,
    simulate_production_drift,
)


def render_drift_tab(sample_dir: Path, fallback_psv: Path) -> None:
    """Render the Data & Concept Drift monitoring tab in Streamlit."""
    st.subheader("📉 Production Model Monitoring: Data & Concept Drift")
    st.markdown(
        "In real-world ICU environments, patient demographics and clinical protocols "
        "change over time. Use the slider below to simulate **production drift** and "
        "see how the MLOps pipeline detects covariate shift and performance decay."
    )

    drift_level = st.slider(
        "Simulate Production Drift Intensity (0.0 = Baseline, 1.0 = Severe Shift)",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
    )

    drift_files = sorted(sample_dir.glob("*.psv")) if sample_dir.exists() else []
    if not drift_files and fallback_psv.exists():
        drift_files = [fallback_psv]

    if not drift_files:
        st.warning("No sample .psv files found for drift comparison.")
        return

    ref_dfs = [pd.read_csv(f, sep="|") for f in drift_files]
    reference_data = pd.concat(ref_dfs, ignore_index=True)
    monitored = [
        c
        for c in ("HR", "O2Sat", "Temp", "SBP", "Resp", "Lactate", "Age")
        if c in reference_data.columns
    ]

    current_data = simulate_production_drift(reference_data, drift_intensity=drift_level)
    drift_report = detect_data_drift(reference_data, current_data, monitored)

    drifted_count = int((drift_report["Drift Detected"] == "YES 🚨").sum())
    total_checked = len(drift_report)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Monitored Vitals", f"{total_checked} features")
    col_m2.metric("Drifted Features (KS p < 0.05)", f"{drifted_count} / {total_checked}")

    if drifted_count >= 2:
        col_m3.metric("Pipeline Status", "RETRAIN REQUIRED", delta="-Alert", delta_color="inverse")
        st.error(
            "🚨 **Data Drift Alert:** Significant shift detected in incoming ICU "
            "vitals. Automated retraining pipeline triggered via CI/CD."
        )
    else:
        col_m3.metric("Pipeline Status", "HEALTHY", delta="Normal")
        st.success("✅ **System Healthy:** Incoming clinical data matches training baseline.")

    st.markdown("### 1. Data Drift Analysis (Kolmogorov-Smirnov Test)")
    st.dataframe(drift_report, use_container_width=True, hide_index=True)

    if "HR" in reference_data.columns:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Histogram(
                x=reference_data["HR"].dropna(),
                name="Training Baseline (Reference)",
                opacity=0.6,
                marker_color="#636EFA",
            )
        )
        fig_dist.add_trace(
            go.Histogram(
                x=current_data["HR"].dropna(),
                name="Production Incoming Data",
                opacity=0.6,
                marker_color="#EF553B",
            )
        )
        fig_dist.update_layout(
            barmode="overlay",
            title="Heart Rate (HR) Distribution Shift: Training vs. Production",
            xaxis_title="Heart Rate (bpm)",
            yaxis_title="Count",
            height=350,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("### 2. Concept Drift Monitoring (Model Decay Over Time)")
    st.caption(
        "Concept drift occurs when the clinical relationship between symptoms "
        "and sepsis changes (e.g., new viral strains or updated ICU protocols)."
    )
    concept_df = get_concept_drift_metrics(drift_level)

    fig_concept = go.Figure()
    fig_concept.add_trace(
        go.Scatter(
            x=concept_df["Period"],
            y=concept_df["ROC-AUC"],
            mode="lines+markers",
            name="Production ROC-AUC",
            line={"color": "#00CC96", "width": 3},
        )
    )
    fig_concept.add_trace(
        go.Scatter(
            x=concept_df["Period"],
            y=concept_df["Alert Threshold (AUC)"],
            mode="lines",
            name="Retraining Threshold (0.78)",
            line={"color": "orange", "dash": "dash"},
        )
    )
    fig_concept.update_layout(
        title="Model Performance Degradation Over 6 Weeks",
        yaxis_title="Score",
        yaxis_range=(0.5, 1.0),
        height=350,
    )
    st.plotly_chart(fig_concept, use_container_width=True)

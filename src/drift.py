from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str],
    p_value_threshold: float = 0.05,
) -> pd.DataFrame:
    results = []
    for col in features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = reference_df[col].dropna()
        curr_vals = current_df[col].dropna()

        if len(ref_vals) == 0 or len(curr_vals) == 0:
            continue

        ks_stat, p_value = ks_2samp(ref_vals, curr_vals)
        is_drifted = bool(p_value < p_value_threshold)

        results.append(
            {
                "Feature": col,
                "Ref Mean": round(float(ref_vals.mean()), 2),
                "Current Mean": round(float(curr_vals.mean()), 2),
                "KS Statistic": round(float(ks_stat), 4),
                "P-Value": round(float(p_value), 4),
                "Drift Detected": "YES 🚨" if is_drifted else "NO ✅",
            }
        )

    return pd.DataFrame(results)


def simulate_production_drift(
    df: pd.DataFrame,
    drift_intensity: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drifted_df = df.copy()

    if drift_intensity <= 0:
        return drifted_df

    if "HR" in drifted_df.columns:
        drifted_df["HR"] = drifted_df["HR"] + (18.0 * drift_intensity) + rng.normal(0, 2, len(df))
    if "Temp" in drifted_df.columns:
        drifted_df["Temp"] = drifted_df["Temp"] + (0.9 * drift_intensity)
    if "Lactate" in drifted_df.columns:
        drifted_df["Lactate"] = drifted_df["Lactate"] + (1.5 * drift_intensity)
    if "Age" in drifted_df.columns:
        drifted_df["Age"] = drifted_df["Age"] + (12.0 * drift_intensity)

    return drifted_df


def get_concept_drift_metrics(drift_intensity: float) -> pd.DataFrame:
    weeks = ["Week 1 (Baseline)", "Week 2", "Week 3", "Week 4", "Week 5", "Week 6 (Current)"]
    base_auc = 0.86
    base_f1 = 0.74

    decay = np.linspace(0, 0.18 * drift_intensity, len(weeks))
    auc_scores = np.clip(base_auc - decay, 0.50, 0.99)
    f1_scores = np.clip(base_f1 - (decay * 1.2), 0.30, 0.99)

    return pd.DataFrame(
        {
            "Period": weeks,
            "ROC-AUC": np.round(auc_scores, 3),
            "F1-Score": np.round(f1_scores, 3),
            "Alert Threshold (AUC)": [0.78] * len(weeks),
        }
    )

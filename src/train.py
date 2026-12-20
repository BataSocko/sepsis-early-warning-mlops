import json

import joblib
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import pandas as pd
from config import (
    EXPERIMENT_NAME,
    FEATURES_PATH,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    MODELS_DIR,
    PATIENT_ID_COL,
    RANDOM_SEED,
    TARGET_COL,
)
from data_loader import load_all_psv_data
from evaluate import evaluate_predictions
from features import build_features
from sklearn.model_selection import GroupShuffleSplit


def train_pipeline() -> dict[str, float]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    raw_df = load_all_psv_data()
    X_all = build_features(raw_df)
    y_all = raw_df[TARGET_COL].values
    groups = raw_df[PATIENT_ID_COL].values

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X_all, y_all, groups=groups))

    X_train, y_train = X_all.iloc[train_idx], y_all[train_idx]
    X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    params = {
        "objective": "binary",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "scale_pos_weight": pos_weight,
        "random_state": RANDOM_SEED,
        "verbose": -1,
    }

    with mlflow.start_run(run_name="lgbm-sepsis-baseline"):
        mlflow.log_params(params)
        mlflow.log_param("train_patients", len(set(groups[train_idx])))
        mlflow.log_param("test_patients", len(set(groups[test_idx])))

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob, threshold=0.5)

        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, artifact_path="model")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(list(X_train.columns), FEATURES_PATH)

        # Save dynamic metrics & test predictions for Streamlit monitoring
        metrics_path = MODELS_DIR / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

        test_preds_df = pd.DataFrame(
            {
                "y_true": y_test,
                "y_prob": y_prob,
                "HR": raw_df.iloc[test_idx]["HR"].values if "HR" in raw_df.columns else 85.0,
                "Lactate": raw_df.iloc[test_idx]["Lactate"].values
                if "Lactate" in raw_df.columns
                else 1.5,
            }
        )
        test_preds_df.to_csv(MODELS_DIR / "test_predictions.csv", index=False)

        print(
            "Training completed successfully! Clinical metrics on the test set:",
            metrics,
        )
        return metrics


if __name__ == "__main__":
    train_pipeline()

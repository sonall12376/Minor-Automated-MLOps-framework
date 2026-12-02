
from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "selected_model.joblib"
DATA_PATH = BASE_DIR / "data" / "open_meteo_processed.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 500
RANDOM_STATE = 42


def run_shap():

    print("\n================================")
    print("OPEN-METEO SHAP ANALYSIS")
    print("================================")

    # Load selected model
    pipeline = joblib.load(MODEL_PATH)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    if classifier.__class__.__name__ != "XGBClassifier":
        raise ValueError(
            "Selected model is not XGBoost."
        )

    # Load validation data (not final test data)
    df = pd.read_csv(DATA_PATH)
    validation = df[df["split"] == "validation"]

    feature_names = list(
        preprocessor.feature_names_in_
    )

    sample = validation.sample(
        n=min(SAMPLE_SIZE, len(validation)),
        random_state=RANDOM_STATE
    )

    X = sample[feature_names]

    # Apply the same preprocessing used in training
    transformed = preprocessor.transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=float
    )

    encoded_names = list(
        preprocessor.get_feature_names_out()
    )

    # Explain the trained classifier
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim != 2:
        raise ValueError(
            "Unexpected SHAP output shape."
        )

    importance = np.abs(shap_values).mean(axis=0)

    if len(importance) != len(encoded_names):
        raise ValueError(
            "SHAP feature count mismatch."
        )

    ranking = pd.DataFrame({
        "feature": encoded_names,
        "mean_abs_shap": importance
    }).sort_values(
        "mean_abs_shap",
        ascending=False
    )

    # Save feature importance
    ranking.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    report = {
        "model": "XGBoost",
        "source": "Open-Meteo Historical Archive",
        "analysis_split": "validation",
        "sample_records": len(sample),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "top_features": ranking.head(20).to_dict(
            orient="records"
        )
    }

    with open(
        OUTPUT_DIR / "diagnosis_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    # Generate SHAP importance chart
    top = ranking.head(15).iloc[::-1]

    plt.figure(figsize=(10, 7))

    plt.barh(
        top["feature"],
        top["mean_abs_shap"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title("Open-Meteo XGBoost Feature Importance")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_feature_importance.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP ANALYSIS COMPLETED")
    print("Sample records:", len(sample))

    print("\nTop 10 Features:")
    print(ranking.head(10).to_string(index=False))

    print("\nReport:",
          OUTPUT_DIR / "diagnosis_report.json")


if __name__ == "__main__":
    run_shap()

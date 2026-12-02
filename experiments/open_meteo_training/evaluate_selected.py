
from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "selected_model.joblib"
DATA_PATH = BASE_DIR / "data" / "open_meteo_processed.csv"
OUTPUT_PATH = BASE_DIR / "reports" / "selected_model_evaluation.json"


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(
            float(precision_score(y, pred, zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(y, pred, zero_division=0)), 4
        ),
        "f1_score": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }


def main():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    features = list(
        model.named_steps["preprocessor"].feature_names_in_
    )

    results = {}

    for split in ["validation", "test"]:
        subset = df[df["split"] == split]

        if subset.empty:
            raise ValueError(f"Empty {split} dataset")

        X = subset[features]
        y = subset["RainTomorrow"]

        results[split] = evaluate(model, X, y)

    report = {
        "model": "XGBoost",
        "model_artifact": str(MODEL_PATH),
        "data_source": "Open-Meteo Historical Archive",
        "training_period": "2015-2023",
        "validation_period": "2024",
        "test_period": "2025",
        "training_records": int(
            (df["split"] == "train").sum()
        ),
        "validation_records": int(
            (df["split"] == "validation").sum()
        ),
        "test_records": int(
            (df["split"] == "test").sum()
        ),
        "features": features,
        "validation_metrics": results["validation"],
        "test_metrics": results["test"],
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nSELECTED MODEL EVALUATION COMPLETED")
    print("Validation F1:", results["validation"]["f1_score"])
    print("Test Accuracy:", results["test"]["accuracy"])
    print("Test F1:", results["test"]["f1_score"])
    print("Test ROC-AUC:", results["test"]["roc_auc"])
    print("Report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

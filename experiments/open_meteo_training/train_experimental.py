
from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "open_meteo_processed.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "avg_temp",
    "min_temp",
    "max_temp",
    "rainfall",
    "wind_speed",
    "air_pressure",
    "latitude",
    "longitude",
    "elevation",
    "month_num",
    "day_of_year"
]

CATEGORICAL_FEATURES = ["station_name"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "RainTomorrow"


def evaluate(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": round(
            float(accuracy_score(y, predictions)), 4
        ),
        "precision": round(
            float(precision_score(
                y, predictions, zero_division=0
            )), 4
        ),
        "recall": round(
            float(recall_score(
                y, predictions, zero_division=0
            )), 4
        ),
        "f1_score": round(
            float(f1_score(
                y, predictions, zero_division=0
            )), 4
        ),
        "roc_auc": round(
            float(roc_auc_score(y, probabilities)), 4
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions
        ).tolist()
    }


def train_model():

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET, "split"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    for name, subset in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        if subset.empty:
            raise ValueError(
                f"{name} dataset is empty."
            )

        if subset[FEATURES].isna().any().any():
            raise ValueError(
                f"Missing feature values in {name}."
            )

        if subset[TARGET].nunique() < 2:
            raise ValueError(
                f"Only one target class in {name}."
            )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            )
        ]
    )

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print("\nTraining experimental XGBoost model...")

    model.fit(X_train, y_train)

    print("Evaluating validation data...")
    validation_metrics = evaluate(
        model, X_val, y_val
    )

    print("Evaluating test data...")
    test_metrics = evaluate(
        model, X_test, y_test
    )

    model_path = MODEL_DIR / "open_meteo_xgboost.joblib"

    joblib.dump(model, model_path)

    report = {
        "model": "XGBoost",
        "data_source": "Open-Meteo Historical Archive",
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_period": "2015-2023",
        "validation_period": "2024",
        "test_period": "2025",
        "features": FEATURES,
        "target": TARGET,
        "target_definition": (
            "Next calendar day total precipitation >= 1 mm"
        ),
        "training_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "model_path": str(model_path)
    }

    report_path = REPORT_DIR / "training_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n================================")
    print("EXPERIMENTAL TRAINING COMPLETED")
    print("================================")

    print("Validation F1:",
          validation_metrics["f1_score"])
    print("Test Accuracy:",
          test_metrics["accuracy"])
    print("Test Precision:",
          test_metrics["precision"])
    print("Test Recall:",
          test_metrics["recall"])
    print("Test F1:",
          test_metrics["f1_score"])
    print("Test ROC-AUC:",
          test_metrics["roc_auc"])

    print("\nModel:", model_path)
    print("Report:", report_path)


if __name__ == "__main__":
    train_model()

import joblib
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "open_meteo_processed.csv"
)

REPORT_DIR = BASE_DIR / "reports"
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
            float(roc_auc_score(
                y, probabilities
            )), 4
        )
    }


def main():

    df = pd.read_csv(DATA_PATH)

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation data is empty."
        )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    # Scaling helps Logistic Regression.
    # Tree models do not require scaling.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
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
    }

    results = []
    trained_models = {}

    print("\n================================")
    print("OPEN-METEO MODEL COMPARISON")
    print("================================")

    for name, classifier in models.items():

        print(f"\nTraining {name}...", flush=True)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        metrics = evaluate(
            pipeline,
            X_val,
            y_val
        )

        results.append({
            "model": name,
            **metrics
        })

        print(
            f"Accuracy={metrics['accuracy']}, "
            f"F1={metrics['f1_score']}, "
            f"ROC-AUC={metrics['roc_auc']}"
        )

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        ["f1_score", "roc_auc"],
        ascending=False
    ).reset_index(drop=True)

    winner = comparison.iloc[0]["model"]
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    selected_model = trained_models[winner]
    model_path = model_dir / "selected_model.joblib"
    joblib.dump(selected_model, model_path)
    print("Selected model saved:", model_path)

    csv_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    json_path = (
        REPORT_DIR / "model_comparison.json"
    )

    comparison.to_csv(
        csv_path,
        index=False
    )

    report = {
        "data_source": "Open-Meteo Historical Archive",
        "selection_metric": "Validation F1 Score",
        "training_period": "2015-2023",
        "validation_period": "2024",
        "test_period": "2025 (reserved)",
        "selected_model": winner,
        "results": comparison.to_dict(
            orient="records"
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n================================")
    print("MODEL COMPARISON COMPLETED")
    print("================================")

    print(comparison.to_string(index=False))
    print("\nSelected Model:", winner)
    print("Saved:", csv_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()

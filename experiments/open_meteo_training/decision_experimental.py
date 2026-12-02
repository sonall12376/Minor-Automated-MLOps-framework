
from pathlib import Path
from datetime import datetime, timezone
import json
import re

BASE_DIR = Path(__file__).resolve().parent

DRIFT_PATH = (
    BASE_DIR / "reports" / "drift"
    / "experimental_drift.json"
)

EVIDENTLY_PATH = (
    BASE_DIR / "reports" / "drift"
    / "experimental_evidently.json"
)

SHAP_PATH = (
    BASE_DIR / "reports" / "shap"
    / "diagnosis_report.json"
)

OUTPUT_PATH = (
    BASE_DIR / "reports" / "drift"
    / "experimental_decision.json"
)

KS_THRESHOLD = 0.05

SEVERITY_ORDER = {
    "No Drift": 0,
    "Low Drift": 1,
    "Moderate Drift": 2,
    "High Drift": 3
}


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_evidently_flags(data):
    """
    Extract feature-level drift flags from
    Evidently's ValueDrift metrics.
    """

    flags = {}

    pattern = re.compile(
        r"ValueDrift\(column=([^,]+),.*threshold=([0-9.]+)\)"
    )

    for metric in data.get("metrics", []):

        name = metric.get("metric_name", "")
        match = pattern.search(name)

        if not match:
            continue

        feature = match.group(1)
        threshold = float(match.group(2))
        value = metric.get("value")

        if value is None:
            continue

        flags[feature] = (
            float(value) < threshold
        )

    return flags


def get_shap_importance(data):

    importance = {}

    for item in data.get("top_features", []):

        feature = item["feature"]

        # Remove ColumnTransformer prefix.
        feature = re.sub(
            r"^(numeric|categorical)__",
            "",
            feature
        )

        importance[feature] = float(
            item["mean_abs_shap"]
        )

    return importance


def generate_decision():

    drift = load_json(DRIFT_PATH)
    evidently = load_json(EVIDENTLY_PATH)
    shap = load_json(SHAP_PATH)

    metrics = drift["features"]

    evidently_flags = get_evidently_flags(
        evidently
    )

    importance = get_shap_importance(shap)

    # Median importance among monitored features.
    available = [
        importance[feature]
        for feature in metrics
        if feature in importance
    ]

    if not available:
        raise ValueError(
            "No SHAP values found for monitored features."
        )

    sorted_values = sorted(available)
    n = len(sorted_values)

    if n % 2:
        median_shap = sorted_values[n // 2]
    else:
        median_shap = (
            sorted_values[n // 2 - 1]
            + sorted_values[n // 2]
        ) / 2

    feature_evidence = []
    confirmed = []
    conflicting = []

    for feature, values in metrics.items():

        psi_severity = values["severity"]
        ks_significant = (
            values["ks_pvalue"] < KS_THRESHOLD
        )

        if feature not in evidently_flags:
            raise ValueError(
                f"Missing Evidently flag for {feature}"
            )

        evidently_drift = evidently_flags[feature]

        psi_drift = psi_severity != "No Drift"

        confirmed_drift = (
            psi_drift
            and ks_significant
            and evidently_drift
        )

        conflict = (
            psi_drift != ks_significant
            or ks_significant != evidently_drift
        )

        shap_value = importance.get(feature)

        if confirmed_drift:

            confirmed.append({
                "feature": feature,
                "severity": psi_severity
            })

            if shap_value is None:
                priority = "Review"
            elif shap_value >= median_shap:
                priority = "High"
            else:
                priority = "Investigate"

        elif conflict:
            conflicting.append(feature)
            priority = "Manual Review"

        else:
            priority = "No Drift"

        feature_evidence.append({
            "feature": feature,
            "psi": values["psi"],
            "psi_severity": psi_severity,
            "ks_pvalue": values["ks_pvalue"],
            "ks_significant": ks_significant,
            "evidently_drift": evidently_drift,
            "confirmed_drift": confirmed_drift,
            "conflicting_evidence": conflict,
            "mean_abs_shap": shap_value,
            "priority": priority
        })

    if confirmed:

        highest = max(
            confirmed,
            key=lambda item: SEVERITY_ORDER[
                item["severity"]
            ]
        )

        severity = highest["severity"]

        decision_map = {
            "Low Drift": "Monitor",
            "Moderate Drift": "Investigate",
            "High Drift": "Retrain"
        }

        final_decision = decision_map[severity]

    elif conflicting:
        final_decision = "Manual Review"

    else:
        final_decision = "Healthy"

    action_map = {
        "Healthy": "No Action Required",
        "Monitor": "Monitor Feature Distribution",
        "Investigate": "Investigate Drifted Features",
        "Retrain": "Evaluate Model for Retraining",
        "Manual Review": "Review Conflicting Drift Results"
    }

    report = {
        "experiment": True,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "decision": {
            "decision": final_decision,
            "action": action_map[final_decision],
            "confidence": "Rule-Based"
        },
        "confirmed_drift_features": confirmed,
        "conflicting_features": conflicting,
        "median_monitored_shap": median_shap,
        "feature_evidence": feature_evidence,
        "limitations": [
            "Evidently and KS use the same statistical test.",
            "Detected data drift does not prove model degradation.",
            "SHAP importance is based on historical validation data.",
            "Retrain means evaluate for retraining, not automatic retraining."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n================================")
    print("EXPERIMENTAL DECISION COMPLETED")
    print("================================")

    print("Final Decision:", final_decision)
    print("Recommended Action:",
          action_map[final_decision])
    print("Confirmed Features:", confirmed)
    print("Conflicting Features:", conflicting)

    print("\nFeature Priorities:")

    for item in feature_evidence:
        print(
            item["feature"],
            "| PSI:", item["psi_severity"],
            "| SHAP:", item["mean_abs_shap"],
            "| Priority:", item["priority"]
        )

    print("\nReport:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_decision()

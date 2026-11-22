
import json
import joblib
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from preprocessing.data_preprocessing import preprocess_data


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def train_random_forest():

    print("\n========== RANDOM FOREST TRAINING ==========\n")

    # Load preprocessed data
    X_train, X_test, y_train, y_test, imputer, scaler = (
        preprocess_data()
    )

    # Load selected features
    with open(RESULTS_DIR / "selected_features.json", "r") as file:
        selected_data = json.load(file)

    # Support both list and dictionary formats
    if isinstance(selected_data, list):
        selected_features = selected_data
    else:
        selected_features = selected_data["selected_features"]

    # Select feature columns
    feature_indices = [
        list(X_train.columns).index(feature)
        for feature in selected_features
    ]

    X_train_selected = X_train.iloc[:, feature_indices]
    X_test_selected = X_test.iloc[:, feature_indices]

    # Load optimized RF parameters
    with open(RESULTS_DIR / "best_rf_parameters.json", "r") as file:
        params = json.load(file)

    n_estimators = params["n_estimators"]
    max_depth = params["max_depth"]

    print("Selected features:", selected_features)
    print("Number of estimators:", n_estimators)
    print("Maximum depth:", max_depth)

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train_selected, y_train)

    # Test predictions
    y_pred = model.predict(X_test_selected)
    y_prob = model.predict_proba(X_test_selected)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print("\n========== RANDOM FOREST TEST RESULTS ==========")
    print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save trained model and metadata
    model_path = MODELS_DIR / "random_forest_model.pkl"
    joblib.dump({
        "model": model,
        "selected_features": selected_features,
        "imputer": imputer,
        "scaler": scaler
    }, model_path)

    # Save metrics
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "selected_features": selected_features
    }

    with open(RESULTS_DIR / "random_forest_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel saved to:", model_path)
    print("Metrics saved to results/random_forest_metrics.json")


if __name__ == "__main__":
    train_random_forest()

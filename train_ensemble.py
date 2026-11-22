
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path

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


def evaluate_ensemble():

    print("\n========== RF + CNN HARD VOTING ENSEMBLE ==========\n")

    # Reproduce the same train-test split and preprocessing
    X_train, X_test, y_train, y_test, imputer, scaler = (
        preprocess_data()
    )

    y_test = np.asarray(y_test, dtype=int)

    # Load Random Forest model and metadata
    rf_data = joblib.load(
        MODELS_DIR / "random_forest_model.pkl"
    )

    rf_model = rf_data["model"]
    selected_features = rf_data["selected_features"]

    # Load CNN model
    cnn_model = tf.keras.models.load_model(
        MODELS_DIR / "cnn_model.keras"
    )

    print("Selected features:", selected_features)

    # Prepare test data
    X_test_selected = X_test[selected_features].copy()

    X_test_cnn = X_test_selected.to_numpy(
        dtype=np.float32
    ).reshape(len(X_test_selected), len(selected_features), 1)

    # Random Forest predictions
    rf_predictions = rf_model.predict(X_test_selected)

    # CNN predictions
    cnn_probabilities = cnn_model.predict(
        X_test_cnn,
        verbose=0
    ).ravel()

    cnn_predictions = (
        cnn_probabilities >= 0.5
    ).astype(int)

    # Hard voting
    # Agreement: use the common prediction.
    # Disagreement (1-1 tie): use Random Forest prediction.
    ensemble_predictions = np.where(
        rf_predictions == cnn_predictions,
        rf_predictions,
        rf_predictions
    )

    # Count agreements and disagreements
    agreements = int(
        np.sum(rf_predictions == cnn_predictions)
    )

    disagreements = len(y_test) - agreements

    # Evaluate ensemble
    accuracy = accuracy_score(
        y_test, ensemble_predictions
    )

    precision = precision_score(
        y_test, ensemble_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, ensemble_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, ensemble_predictions,
        zero_division=0
    )

    # Use RF probability as the tie-broken ensemble score.
    # This is for ROC-AUC only, not hard voting.
    rf_probabilities = rf_model.predict_proba(
        X_test_selected
    )[:, 1]

    auc = roc_auc_score(
        y_test, rf_probabilities
    )

    print("\n========== VOTING DETAILS ==========")
    print("Total test records:", len(y_test))
    print("Model agreements:", agreements)
    print("Model disagreements (ties):", disagreements)
    print("Tie-break rule: Random Forest")

    print("\n========== ENSEMBLE TEST RESULTS ==========")

    print(
        f"Accuracy  : {accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test, ensemble_predictions
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            ensemble_predictions,
            zero_division=0
        )
    )

    # Compare all three models
    rf_accuracy = accuracy_score(
        y_test, rf_predictions
    )

    cnn_accuracy = accuracy_score(
        y_test, cnn_predictions
    )

    comparison = {
        "Random Forest": {
            "accuracy": float(rf_accuracy)
        },
        "CNN": {
            "accuracy": float(cnn_accuracy)
        },
        "RF + CNN Hard Voting": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "agreements": agreements,
            "disagreements": disagreements,
            "tie_break": "Random Forest"
        }
    }

    with open(
        RESULTS_DIR / "ensemble_metrics.json",
        "w"
    ) as file:
        json.dump(comparison, file, indent=4)

    # Save individual and ensemble predictions
    prediction_results = pd.DataFrame({
        "Actual": y_test,
        "Random_Forest": rf_predictions,
        "CNN": cnn_predictions,
        "Ensemble": ensemble_predictions
    })

    prediction_results.to_csv(
        RESULTS_DIR / "ensemble_predictions.csv",
        index=False
    )

    print("\nSaved ensemble metrics:")
    print("results/ensemble_metrics.json")

    print("\nSaved predictions:")
    print("results/ensemble_predictions.csv")

    print("\nEnsemble evaluation completed!")


if __name__ == "__main__":
    evaluate_ensemble()

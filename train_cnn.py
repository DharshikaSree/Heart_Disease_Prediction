
import json
import joblib
import numpy as np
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


# Project directories
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def train_cnn():

    print("\n========== 1D CNN TRAINING ==========\n")

    # Reproducibility
    tf.keras.utils.set_random_seed(42)

    # Load preprocessed dataset
    X_train, X_test, y_train, y_test, imputer, scaler = (
        preprocess_data()
    )

    # Load selected features
    with open(RESULTS_DIR / "selected_features.json", "r") as file:
        selected_data = json.load(file)

    if isinstance(selected_data, list):
        selected_features = selected_data
    else:
        selected_features = selected_data["selected_features"]

    # Select the same eight features used by Random Forest
    X_train_selected = X_train[selected_features].to_numpy(
        dtype=np.float32
    )

    X_test_selected = X_test[selected_features].to_numpy(
        dtype=np.float32
    )

    y_train = np.asarray(y_train, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int32)

    # CNN input shape: (samples, features, channels)
    X_train_cnn = X_train_selected.reshape(
        X_train_selected.shape[0],
        X_train_selected.shape[1],
        1
    )

    X_test_cnn = X_test_selected.reshape(
        X_test_selected.shape[0],
        X_test_selected.shape[1],
        1
    )

    print("Selected features:", selected_features)
    print("CNN training input shape:", X_train_cnn.shape)
    print("CNN testing input shape:", X_test_cnn.shape)

    # Build the 1D CNN architecture
    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(len(selected_features), 1)
        ),

        tf.keras.layers.Conv1D(
            filters=34,
            kernel_size=2,
            activation="relu"
        ),

        tf.keras.layers.MaxPooling1D(
            pool_size=2
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            50,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    # Compile CNN
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\n========== CNN MODEL SUMMARY ==========")
    model.summary()

    # Train CNN
    history = model.fit(
        X_train_cnn,
        y_train,
        epochs=100,
        batch_size=16,
        validation_split=0.20,
        shuffle=True,
        verbose=1
    )

    # Predict on untouched test data
    y_prob = model.predict(
        X_test_cnn,
        verbose=0
    ).ravel()

    y_pred = (y_prob >= 0.5).astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    print("\n========== CNN TEST RESULTS ==========")

    print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    # Save trained CNN
    model_path = MODELS_DIR / "cnn_model.keras"
    model.save(model_path)

    # Save preprocessing information and feature names
    joblib.dump(
        {
            "selected_features": selected_features,
            "imputer": imputer,
            "scaler": scaler
        },
        MODELS_DIR / "cnn_metadata.pkl"
    )

    # Save metrics
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "selected_features": selected_features,
        "epochs": 100,
        "batch_size": 16
    }

    with open(
        RESULTS_DIR / "cnn_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save training history
    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(
        RESULTS_DIR / "cnn_training_history.json",
        "w"
    ) as file:
        json.dump(history_data, file, indent=4)

    print("\nCNN model saved to:", model_path)
    print("CNN metrics saved successfully.")
    print("CNN training history saved successfully.")

    print("\n1D CNN training completed!")


if __name__ == "__main__":
    train_cnn()

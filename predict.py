
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent

RF_MODEL_PATH = ROOT / "models" / "random_forest_model.pkl"
CNN_MODEL_PATH = ROOT / "models" / "cnn_model.keras"
CNN_METADATA_PATH = ROOT / "models" / "cnn_metadata.pkl"

ALL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]


def get_patient_input():

    print("\n========== HEART DISEASE PREDICTION ==========")
    print("Enter the patient's information below.\n")

    patient = {}

    input_ranges = {
        "age": (1, 120),
        "sex": (0, 1),
        "cp": (1, 4),
        "trestbps": (50, 250),
        "chol": (50, 700),
        "fbs": (0, 1),
        "restecg": (0, 2),
        "thalach": (50, 250),
        "exang": (0, 1),
        "oldpeak": (0, 10),
        "slope": (1, 3),
        "ca": (0, 3),
        "thal": (3, 7)
    }

    categorical_features = [
        "sex", "cp", "fbs", "restecg",
        "exang", "slope", "ca", "thal"
    ]

    for feature in ALL_FEATURES:

        while True:
            try:
                value = float(input(f"Enter {feature}: "))

                minimum, maximum = input_ranges[feature]

                if not minimum <= value <= maximum:
                    print(
                        f"Enter a value between {minimum} and {maximum}."
                    )
                    continue

                if (
                    feature in categorical_features
                    and not value.is_integer()
                ):
                    print("This feature requires a whole number.")
                    continue

                patient[feature] = value
                break

            except ValueError:
                print("Invalid input. Please enter a number.")

    return pd.DataFrame([patient], columns=ALL_FEATURES)


def preprocess_input(patient_df, imputer, scaler, selected_features):

    patient_imputed = pd.DataFrame(
        imputer.transform(patient_df),
        columns=ALL_FEATURES
    )

    patient_scaled = pd.DataFrame(
        scaler.transform(patient_imputed),
        columns=ALL_FEATURES
    )

    return patient_scaled[selected_features]


def predict_heart_disease():

    # Check model files
    required_files = [
        RF_MODEL_PATH,
        CNN_MODEL_PATH,
        CNN_METADATA_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            print(f"Required model file not found: {file_path}")
            return

    print("\nLoading Random Forest and CNN models...")

    # Load Random Forest
    rf_saved_data = joblib.load(RF_MODEL_PATH)

    rf_model = rf_saved_data["model"]
    rf_features = rf_saved_data["selected_features"]
    rf_imputer = rf_saved_data["imputer"]
    rf_scaler = rf_saved_data["scaler"]

    # Load CNN and its preprocessing metadata
    cnn_model = load_model(CNN_MODEL_PATH)
    cnn_metadata = joblib.load(CNN_METADATA_PATH)

    cnn_features = cnn_metadata["selected_features"]
    cnn_imputer = cnn_metadata["imputer"]
    cnn_scaler = cnn_metadata["scaler"]

    patient_df = get_patient_input()

    # Random Forest preprocessing
    rf_input = preprocess_input(
        patient_df,
        rf_imputer,
        rf_scaler,
        rf_features
    )

    # CNN preprocessing
    cnn_input = preprocess_input(
        patient_df,
        cnn_imputer,
        cnn_scaler,
        cnn_features
    )

    # Random Forest prediction
    rf_prediction = int(rf_model.predict(rf_input)[0])

    rf_probabilities = rf_model.predict_proba(rf_input)[0]

    rf_class_indices = list(rf_model.classes_)
    rf_probability_map = {
        int(class_label): float(probability)
        for class_label, probability in zip(
            rf_class_indices, rf_probabilities
        )
    }

    rf_class_0_probability = rf_probability_map[0]
    rf_class_1_probability = rf_probability_map[1]

    # CNN prediction
    cnn_array = np.asarray(cnn_input, dtype=np.float32)
    cnn_array = cnn_array.reshape(
        cnn_array.shape[0],
        cnn_array.shape[1],
        1
    )

    cnn_probability = float(
        cnn_model.predict(cnn_array, verbose=0)[0][0]
    )

    cnn_prediction = 1 if cnn_probability >= 0.5 else 0

    cnn_class_0_probability = 1 - cnn_probability
    cnn_class_1_probability = cnn_probability

    # Hard voting with Random Forest tie-break
    if rf_prediction == cnn_prediction:
        final_prediction = rf_prediction
        voting_result = "Both models agree"
    else:
        final_prediction = rf_prediction
        voting_result = "Models disagree - Random Forest tie-break applied"

    # Display results
    print("\n========== ENSEMBLE PREDICTION RESULT ==========")

    print("\n--- Random Forest ---")
    print(f"Prediction: Class {rf_prediction}")
    print(f"Class 0 probability: {rf_class_0_probability * 100:.2f}%")
    print(f"Class 1 probability: {rf_class_1_probability * 100:.2f}%")

    print("\n--- CNN ---")
    print(f"Prediction: Class {cnn_prediction}")
    print(f"Class 0 probability: {cnn_class_0_probability * 100:.2f}%")
    print(f"Class 1 probability: {cnn_class_1_probability * 100:.2f}%")

    print("\n--- HARD VOTING RESULT ---")
    print(f"Voting status: {voting_result}")

    if final_prediction == 1:
        print("\nFinal Prediction: HEART DISEASE DETECTED")
    else:
        print("\nFinal Prediction: NO HEART DISEASE DETECTED")

    print(f"Final predicted class: {final_prediction}")

    print("\nNote: This is an academic prediction system,")
    print("not a medical diagnosis. Consult a qualified")
    print("healthcare professional for medical assessment.")


if __name__ == "__main__":
    predict_heart_disease()

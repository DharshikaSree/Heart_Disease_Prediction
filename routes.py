
import os
import joblib
import numpy as np

from flask import Blueprint, render_template, request

main = Blueprint("main", __name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")

# Load the trained model and preprocessing objects
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
selected_features = saved_data["selected_features"]
imputer = saved_data["imputer"]
scaler = saved_data["scaler"]


FEATURES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Slope",
    "ca": "Major Vessels",
    "thal": "Thalassemia"
}


@main.route("/")
def home():
    return render_template("index.html")


@main.route("/predict", methods=["POST"])
def predict():

    try:
        values = {
            feature: float(request.form[feature])
            for feature in FEATURES
        }

        # Validate that values are finite
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("Please enter valid numeric values.")

        # Cleveland dataset input validation
        bounds = {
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

        for feature, (minimum, maximum) in bounds.items():
            if not minimum <= values[feature] <= maximum:
                raise ValueError(
                    f"{FEATURES[feature]} must be between "
                    f"{minimum} and {maximum}."
                )

        # Prepare input in original feature order
        input_array = np.array(
            [[values[f] for f in FEATURES]],
            dtype=float
        )

        # Apply saved preprocessing
        input_imputed = imputer.transform(input_array)
        input_scaled = scaler.transform(input_imputed)

        # Select GA+CSA features in their saved order
        feature_indices = [
            list(FEATURES).index(feature)
            for feature in selected_features
        ]

        input_selected = input_scaled[:, feature_indices]

        prediction = int(model.predict(input_selected)[0])

        probabilities = model.predict_proba(input_selected)[0]

        no_disease_probability = float(probabilities[0]) * 100
        disease_probability = float(probabilities[1]) * 100

        result = (
            "Heart Disease Detected"
            if prediction == 1
            else "No Heart Disease Detected"
        )

        return render_template(
            "result.html",
            result=result,
            prediction=prediction,
            disease_probability=round(disease_probability, 2),
            no_disease_probability=round(no_disease_probability, 2),
            values=values
        )

    except (ValueError, KeyError) as error:
        return render_template(
            "index.html",
            error=str(error)
        ), 400

    except Exception:
        return render_template(
            "index.html",
            error="Unable to process the prediction. Please check your inputs."
        ), 500

import os
import joblib
import numpy as np

from flask import Blueprint, render_template, request
from tensorflow.keras.models import load_model

main = Blueprint("main", __name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model paths
RF_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_model.pkl"
)

CNN_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "cnn_model.keras"
)

CNN_METADATA_PATH = os.path.join(
    BASE_DIR, "models", "cnn_metadata.pkl"
)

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


FEATURES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Slope",
    "ca": "Major Vessels",
    "thal": "Thalassemia"
}


BOUNDS = {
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

CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


def preprocess_input(values, imputer, scaler, selected_features):

    input_array = np.array(
        [[values[feature] for feature in FEATURES]],
        dtype=float
    )

    input_imputed = imputer.transform(input_array)
    input_scaled = scaler.transform(input_imputed)

    feature_indices = [
        list(FEATURES).index(feature)
        for feature in selected_features
    ]

    return input_scaled[:, feature_indices]


@main.route("/")
def home():
    return render_template("index.html")


@main.route("/predict", methods=["POST"])
def predict():

    try:
        # Read patient inputs
        values = {
            feature: float(request.form[feature])
            for feature in FEATURES
        }

        # Check finite values
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("Please enter valid numeric values.")

        # Validate ranges
        for feature, (minimum, maximum) in BOUNDS.items():

            if not minimum <= values[feature] <= maximum:
                raise ValueError(
                    f"{FEATURES[feature]} must be between "
                    f"{minimum} and {maximum}."
                )

        # Validate categorical values
        for feature in CATEGORICAL_FEATURES:

            if not values[feature].is_integer():
                raise ValueError(
                    f"{FEATURES[feature]} must be a whole number."
                )

        # -----------------------------
        # RANDOM FOREST PREDICTION
        # -----------------------------

        rf_input = preprocess_input(
            values,
            rf_imputer,
            rf_scaler,
            rf_features
        )

        rf_prediction = int(rf_model.predict(rf_input)[0])

        rf_probabilities = rf_model.predict_proba(rf_input)[0]

        rf_probability_map = {
            int(label): float(probability)
            for label, probability in zip(
                rf_model.classes_,
                rf_probabilities
            )
        }

        rf_class_0_probability = rf_probability_map[0] * 100
        rf_class_1_probability = rf_probability_map[1] * 100

        # -----------------------------
        # CNN PREDICTION
        # -----------------------------

        cnn_input = preprocess_input(
            values,
            cnn_imputer,
            cnn_scaler,
            cnn_features
        )

        cnn_input = np.asarray(
            cnn_input,
            dtype=np.float32
        ).reshape(1, len(cnn_features), 1)

        cnn_probability = float(
            cnn_model.predict(cnn_input, verbose=0)[0][0]
        )

        cnn_prediction = (
            1 if cnn_probability >= 0.5 else 0
        )

        cnn_class_0_probability = (
            1 - cnn_probability
        ) * 100

        cnn_class_1_probability = (
            cnn_probability
        ) * 100

        # -----------------------------
        # HARD VOTING
        # -----------------------------

        if rf_prediction == cnn_prediction:

            final_prediction = rf_prediction
            voting_result = "Both models agree"

        else:

            # Tie-breaking rule: Random Forest
            final_prediction = rf_prediction
            voting_result = (
                "Models disagree - Random Forest tie-break applied"
            )

        # Final result
        result = (
            "Heart Disease Detected"
            if final_prediction == 1
            else "No Heart Disease Detected"
        )

        return render_template(
            "result.html",

            result=result,
            prediction=final_prediction,

            rf_prediction=rf_prediction,
            cnn_prediction=cnn_prediction,

            rf_class_0_probability=round(
                rf_class_0_probability, 2
            ),
            rf_class_1_probability=round(
                rf_class_1_probability, 2
            ),

            cnn_class_0_probability=round(
                cnn_class_0_probability, 2
            ),
            cnn_class_1_probability=round(
                cnn_class_1_probability, 2
            ),

            voting_result=voting_result,

            # Temporary compatibility with the existing result template.
            # These are RF probabilities, not ensemble probabilities.
            no_disease_probability=round(
                rf_class_0_probability, 2
            ),
            disease_probability=round(
                rf_class_1_probability, 2
            ),

            values=values
        )

    except (ValueError, KeyError) as error:

        return render_template(
            "index.html",
            error=str(error)
        ), 400

    except Exception as error:

        print("Prediction error:", error)

        return render_template(
            "index.html",
            error="Unable to process the prediction. Please check your inputs."
        ), 500

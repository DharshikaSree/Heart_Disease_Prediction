
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


def preprocess_data(dataset_path="Dataset/heart_binary.csv"):

    print("\n========== HEART DISEASE PREPROCESSING ==========\n")

    # 1. Load dataset
    df = pd.read_csv(dataset_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    print("Original dataset shape:", df.shape)

    # 2. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # 3. Missing-value handling
    imputer = SimpleImputer(strategy="median")

    X_train = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )

    X_test = pd.DataFrame(
        imputer.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    print("\nMissing values handled successfully.")

    # 4. IQR outlier detection
    # Apply only to continuous numerical features
    continuous_features = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak"
    ]

    Q1 = X_train[continuous_features].quantile(0.25)
    Q3 = X_train[continuous_features].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify outliers in training data
    train_mask = (
        (X_train[continuous_features] >= lower_bound) &
        (X_train[continuous_features] <= upper_bound)
    ).all(axis=1)

    print("\n========== IQR OUTLIER HANDLING ==========")

    print("Continuous features:", continuous_features)
    print("Training records before:", len(X_train))
    print("Training outliers detected:", (~train_mask).sum())

    # Remove outliers from training data only
    X_train = X_train.loc[train_mask].copy()
    y_train = y_train.loc[train_mask].copy()

    # Keep every test observation
    print("\nTraining records after:", len(X_train))
    print("Testing records retained:", len(X_test))

    # 5. Min-Max normalization
    scaler = MinMaxScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    print("\n========== MIN-MAX NORMALIZATION ==========")

    print("Training minimum:", X_train_scaled.min().min())
    print("Training maximum:", X_train_scaled.max().max())

    print("Testing minimum:", X_test_scaled.min().min())
    print("Testing maximum:", X_test_scaled.max().max())

    # 6. Final dataset information
    print("\n========== FINAL DATASET ==========")

    print("Training feature shape:", X_train_scaled.shape)
    print("Testing feature shape:", X_test_scaled.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting target distribution:")
    print(y_test.value_counts().sort_index())

    print("\nPreprocessing completed successfully!")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        imputer,
        scaler
    )


if __name__ == "__main__":
    preprocess_data()

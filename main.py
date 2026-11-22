
import pandas as pd
from pathlib import Path

# Dataset path
DATASET_PATH = Path("Dataset/heart.csv")

# Cleveland dataset column names
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]


def load_dataset():
    print("\n========== HEART DISEASE DATASET VALIDATION ==========\n")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Load dataset
    df = pd.read_csv(
        DATASET_PATH,
        header=None,
        names=columns,
        na_values="?",
        skipinitialspace=True
    )

    print("Dataset loaded successfully!")

    # Validate dimensions
    print("\nDataset shape:", df.shape)

    if df.shape != (303, 14):
        raise ValueError(
            f"Expected 303 rows and 14 columns, "
            f"but found {df.shape}"
        )

    print("Record count: 303")
    print("Attribute count: 14")

    # Convert columns to numeric
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Display missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Display original target distribution
    print("\nOriginal target distribution:")
    print(df["num"].value_counts(dropna=False).sort_index())

    # Validate target values
    valid_targets = {0, 1, 2, 3, 4}
    actual_targets = set(df["num"].dropna().unique())

    if not actual_targets.issubset(valid_targets):
        raise ValueError("Unexpected target values found!")

    # Convert target into binary classification
    df["target"] = (df["num"] > 0).astype(int)

    # Remove original target column
    df = df.drop(columns=["num"])

    print("\nBinary target distribution:")
    print(df["target"].value_counts().sort_index())

    # Save prepared dataset
    output_path = Path("Dataset/heart_binary.csv")
    df.to_csv(output_path, index=False)

    print("\nPrepared dataset saved to:", output_path)
    print("\nFinal dataset preview:")
    print(df.head())

    print("\nDataset validation completed!")


if __name__ == "__main__":
    load_dataset()

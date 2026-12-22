"""Data pipeline for the IBM HR Employee Attrition dataset.

Steps: load -> clean -> split features/target -> stratified train/test split.
No scaling/encoding happens here on the full dataset: the preprocessing
ColumnTransformer is fitted inside an sklearn Pipeline on the training set only
(see train_model.py), which prevents data leakage.
"""

from pathlib import Path  # Imports Path to build OS-independent file paths.

import pandas as pd  # Imports pandas for reading and manipulating tabular data.
from sklearn.compose import ColumnTransformer  # Applies different transforms to different column groups.
from sklearn.model_selection import train_test_split  # Splits data into train and test sets.
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Encoder for categorical columns, scaler for numeric columns.

BASE_DIR = Path(__file__).resolve().parent  # Absolute path of the folder containing this script.
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"  # Path to the raw dataset CSV file.
ARTIFACTS_DIR = BASE_DIR / "artifacts"  # Folder where generated models, metrics and charts are saved.

TARGET = "Attrition"  # Name of the target column we want to predict.

# ID / constant columns that carry no predictive information.
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]  # Columns to remove during cleaning.

RANDOM_STATE = 42  # Fixed seed so results are reproducible.
TEST_SIZE = 0.2  # 20 percent of the data is used for testing.


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset (utf-8-sig handles the BOM in the IBM file)."""
    df = pd.read_csv(path, encoding="utf-8-sig")  # Reads the CSV using utf-8-sig to strip the byte order mark.
    return df  # Returns the loaded DataFrame.


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset: strip column names, drop useless columns, impute missing,
    and encode the target as 1 (Yes) / 0 (No)."""
    df = df.copy()  # Makes a copy so the original DataFrame is not modified.
    df.columns = [c.strip() for c in df.columns]  # Removes accidental spaces around column names.

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")  # Drops ID and constant columns if present.

    # Simple imputation (the IBM dataset has no missing values, but keep it robust).
    for col in df.columns:  # Loops over every column to check for missing values.
        if df[col].isna().any():  # Checks whether this column has at least one missing value.
            if pd.api.types.is_numeric_dtype(df[col]):  # If the column is numeric...
                df[col] = df[col].fillna(df[col].median())  # ...fills missing values with the median.
            else:  # Otherwise the column is categorical...
                df[col] = df[col].fillna(df[col].mode()[0])  # ...fills missing values with the most frequent value.

    if TARGET in df.columns and df[TARGET].dtype == object:  # If the target is still text (Yes/No)...
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})  # ...converts it into binary numbers 1 and 0.

    return df  # Returns the cleaned DataFrame.


def split_features_target(df: pd.DataFrame):
    """Return X (features) and y (binary target)."""
    X = df.drop(columns=[TARGET])  # All columns except the target are the input features.
    y = df[TARGET].astype(int)  # The target column is cast to integers (0/1).
    return X, y  # Returns the feature matrix and target vector.


def get_feature_types(X: pd.DataFrame):
    """Return (numeric_columns, categorical_columns)."""
    numeric = X.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns.tolist()  # Collects all numeric column names.
    categorical = [c for c in X.columns if c not in numeric]  # Every non-numeric column is treated as categorical.
    return numeric, categorical  # Returns both column lists.


def build_preprocessor(numeric_cols, categorical_cols) -> ColumnTransformer:
    """Build the preprocessing transformer (scaler for numeric, one-hot for categorical)."""
    return ColumnTransformer(  # Creates a transformer that handles column groups differently.
        transformers=[  # List of (name, transformer, columns) triples.
            ("num", StandardScaler(), numeric_cols),  # Standardises numeric columns to mean 0 and std 1.
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),  # One-hot encodes categorical columns and ignores unseen categories.
        ],
        remainder="drop",  # Any column not listed is dropped.
    )


def split_data(X: pd.DataFrame, y: pd.Series):
    """Stratified train/test split with a fixed random state for reproducibility."""
    return train_test_split(  # Splits X and y into training and testing subsets.
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE  # Keeps class proportions in both sets and fixes the seed.
    )


if __name__ == "__main__":  # Runs the quick data check only when this file is executed directly.
    raw = load_data()  # Loads the raw dataset.
    print("Raw shape:", raw.shape)  # Prints the number of rows and columns.
    print("Missing values:", int(raw.isna().sum().sum()))  # Prints the total number of missing cells.
    clean = clean_data(raw)  # Cleans the dataset.
    X, y = split_features_target(clean)  # Separates features and target.
    num, cat = get_feature_types(X)  # Finds numeric and categorical feature columns.
    X_train, X_test, y_train, y_test = split_data(X, y)  # Splits into train and test sets.
    print("Clean shape:", clean.shape)  # Prints the cleaned dataset shape.
    print("Numeric features:", len(num), "| Categorical features:", len(cat))  # Prints how many features of each type exist.
    print("Train:", X_train.shape, "Test:", X_test.shape)  # Prints train and test sizes.
    print("Attrition rate train/test:",  # Prints the class balance in each split.
          round(float(y_train.mean()), 4), round(float(y_test.mean()), 4))  # Mean of a 0/1 target equals the attrition rate.

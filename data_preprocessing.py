"""
data_preprocessing.py
---------------------
Loads, cleans, and preprocesses the real Credit Card Fraud Detection dataset.

Dataset: Credit Card Fraud Detection (ULB / Kaggle)
  - 284,807 transactions, 492 frauds (~0.172%)
  - Features: Time, V1-V28 (PCA-transformed), Amount, Class (0=legit, 1=fraud)
  - Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

NOTE: This pipeline requires the REAL creditcard.csv. No synthetic fallback.
If the file is missing, place creditcard.csv in the data/ directory.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_CSV    = os.path.join(DATA_DIR, "creditcard.csv")
PROCESSED_TRAIN = os.path.join(DATA_DIR, "train_processed.csv")
PROCESSED_TEST  = os.path.join(DATA_DIR, "test_processed.csv")
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42

# ── helpers ────────────────────────────────────────────────────────────────────

def load_raw_data() -> pd.DataFrame:
    """
    Load the real Credit Card Fraud Detection dataset.
    Raises FileNotFoundError if creditcard.csv is missing.
    No synthetic fallback.
    """
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(
            f"Real dataset not found at: {RAW_CSV}\n"
            "Please download creditcard.csv from:\n"
            "  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"and place it in: {DATA_DIR}"
        )

    logger.info(f"Loading real dataset from {RAW_CSV} ...")
    df = pd.read_csv(RAW_CSV)

    # Validate schema
    required_cols = {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
    missing_cols  = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset schema mismatch. Missing columns: {sorted(missing_cols)}\n"
            "Ensure you are using the ULB creditcard.csv (31 columns)."
        )

    logger.info(
        f"Dataset loaded: {len(df):,} rows, {len(df.columns)} columns | "
        f"Fraud: {df['Class'].sum():,} ({df['Class'].mean()*100:.4f}%)"
    )
    return df


def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
      1. Remove duplicates
      2. Handle missing values
      3. Feature engineering (Hour, LogAmount)
      4. Train/test split (stratified)
      5. Fit RobustScaler on training set only
      6. Apply scaling
      7. Save processed splits + scaler + feature names

    Returns: X_train, X_test, y_train, y_test (as DataFrames/Series)
    """
    logger.info("Starting preprocessing pipeline...")

    # 1. Remove duplicates
    initial_len = len(df)
    df = df.drop_duplicates()
    logger.info(f"Removed {initial_len - len(df)} duplicate rows.")

    # 2. Handle missing values
    missing = df.isnull().sum().sum()
    if missing > 0:
        logger.info(f"Found {missing} missing values – dropping affected rows.")
        df = df.dropna()
    else:
        logger.info("No missing values found.")

    # 3. Feature engineering
    # Hour of day (Time is seconds from start; mod 86400 → seconds in day → / 3600 → hour)
    df = df.copy()
    df["Hour"]      = (df["Time"] % 86400) / 3600          # 0–24
    df["LogAmount"] = np.log1p(df["Amount"])                # log(1+amount) to reduce skew
    # Amount × hour interaction (high-value late-night transactions are risky)
    df["AmountHour"] = df["LogAmount"] * df["Hour"]

    logger.info("Feature engineering done: Hour, LogAmount, AmountHour added.")

    # 4. Separate features & target
    feature_cols = [c for c in df.columns if c not in ("Class",)]
    X = df[feature_cols]
    y = df["Class"]

    # 5. Stratified train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")
    logger.info(f"Fraud in train: {y_train.sum()} | Fraud in test: {y_test.sum()}")

    # 6. Scale Amount, Time, and engineered features with RobustScaler
    #    (RobustScaler is robust to outliers common in transaction amounts)
    scale_cols = ["Time", "Amount", "Hour", "LogAmount", "AmountHour"]
    scaler = RobustScaler()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols]  = scaler.transform(X_test[scale_cols])

    logger.info("Scaling applied (RobustScaler fitted on training set only).")

    # 7. Save artifacts
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(list(X_train.columns), FEATURE_NAMES_PATH)

    train_df = X_train.copy()
    train_df["Class"] = y_train.values
    test_df  = X_test.copy()
    test_df["Class"]  = y_test.values

    train_df.to_csv(PROCESSED_TRAIN, index=False)
    test_df.to_csv(PROCESSED_TEST,   index=False)

    logger.info(f"Scaler saved to {SCALER_PATH}")
    logger.info(f"Feature names saved to {FEATURE_NAMES_PATH}")
    logger.info(f"Processed train/test CSVs saved to {DATA_DIR}")

    return X_train, X_test, y_train, y_test


def load_processed_data():
    """Load already-processed train/test splits from disk."""
    train_df = pd.read_csv(PROCESSED_TRAIN)
    test_df  = pd.read_csv(PROCESSED_TEST)
    feature_names = joblib.load(FEATURE_NAMES_PATH)

    X_train = train_df[feature_names]
    y_train = train_df["Class"]
    X_test  = test_df[feature_names]
    y_test  = test_df["Class"]

    return X_train, X_test, y_train, y_test


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_raw_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    logger.info("Preprocessing complete.")
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test  shape: {X_test.shape}")

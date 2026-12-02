"""Preprocessing and feature engineering pipeline for Telco Customer Churn.
Implements Section 4 of the project specification:
4.1 Identifier removal (customerID)
4.2 Numeric coercion and median imputation for TotalCharges
4.3 Categorical encoding:
    - Binary categorical variables label-encoded: x in {0, 1}
    - Multi-class categorical variables one-hot encoded with K-1 dummies (drop_first=True)
4.4 Feature scaling:
    - Numeric features (tenure, MonthlyCharges, TotalCharges) standardized via StandardScaler
Also provides stratified train/test split and OOD generalization gap split (Section 7.3).
"""

import os
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


BINARY_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

# Binary mapping dictionaries
BINARY_MAPS = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

MULTICLASS_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


class ChurnPreprocessor:
    """End-to-end reproducible preprocessing and feature engineering pipeline."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns: List[str] = []
        self.dummy_columns: List[str] = []
        self.is_fitted: bool = False
        self.total_charges_median: float = 0.0

    def clean_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply Section 4.1 & 4.2: drop customerID and coerce TotalCharges."""
        df_clean = df.copy()
        if "customerID" in df_clean.columns:
            df_clean = df_clean.drop(columns=["customerID"])

        # Coerce TotalCharges
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
        if self.is_fitted:
            df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(self.total_charges_median)
        else:
            self.total_charges_median = float(df_clean["TotalCharges"].median())
            df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(self.total_charges_median)

        return df_clean

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode binary features as {0, 1} and multi-class features with K-1 dummies."""
        df_enc = df.copy()

        # Binary label encoding
        for col in BINARY_COLUMNS:
            if col in df_enc.columns:
                df_enc[col] = df_enc[col].map(BINARY_MAPS[col]).fillna(0).astype(int)

        # SeniorCitizen is already {0, 1}
        if "SeniorCitizen" in df_enc.columns:
            df_enc["SeniorCitizen"] = df_enc["SeniorCitizen"].astype(int)

        # Multi-class one-hot encoding with drop_first=True (K-1 dummies)
        present_multi = [c for c in MULTICLASS_COLUMNS if c in df_enc.columns]
        if present_multi:
            df_enc = pd.get_dummies(df_enc, columns=present_multi, drop_first=True, dtype=int)

        return df_enc

    def fit(self, df: pd.DataFrame) -> "ChurnPreprocessor":
        """Fit scaler and record dummy columns from training data."""
        df_clean = self.clean_raw(df)
        if "Churn" in df_clean.columns:
            df_clean = df_clean.drop(columns=["Churn"])

        df_enc = self._encode_categoricals(df_clean)
        self.scaler.fit(df_enc[NUMERIC_COLUMNS])

        # Record exact column names after encoding
        self.feature_columns = list(df_enc.columns)
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform dataset using fitted scaler and feature alignment."""
        if not self.is_fitted:
            raise RuntimeError("ChurnPreprocessor must be fitted before transforming data.")

        df_clean = self.clean_raw(df)
        if "Churn" in df_clean.columns:
            df_clean = df_clean.drop(columns=["Churn"])

        df_enc = self._encode_categoricals(df_clean)

        # Align columns to match training features exactly (handle unseen categories or missing dummies)
        for col in self.feature_columns:
            if col not in df_enc.columns:
                df_enc[col] = 0
        df_enc = df_enc[self.feature_columns]

        # Scale numeric features
        df_enc[NUMERIC_COLUMNS] = self.scaler.transform(df_enc[NUMERIC_COLUMNS])
        return df_enc

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessor and transform data."""
        return self.fit(df).transform(df)

    def save(self, filepath: str = "models/preprocessor.joblib") -> None:
        """Persist fitted preprocessor artifact."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str = "models/preprocessor.joblib") -> "ChurnPreprocessor":
        """Load fitted preprocessor artifact."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at {filepath}")
        return joblib.load(filepath)


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    save_preprocessor: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ChurnPreprocessor]:
    """Execute Section 4 preprocessing with an 80/20 stratified split.
    
    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    preprocessor = ChurnPreprocessor()
    df_clean = preprocessor.clean_raw(df)

    # Extract target label (0 = Retained, 1 = Churned)
    y = (df_clean["Churn"] == "Yes").astype(int)
    X_raw = df_clean.drop(columns=["Churn"])

    # 80/20 stratified train/test split to maintain class ratio (Section 8)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit preprocessor only on training data (preventing data leakage)
    preprocessor.fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    if save_preprocessor:
        preprocessor.save("models/preprocessor.joblib")

    return X_train, X_test, y_train, y_test, preprocessor


def prepare_ood_generalization_split(
    df: pd.DataFrame,
    train_tenure_max: int = 48,
    ood_tenure_min: int = 60,
    test_size: float = 0.20,
    random_state: int = 42
) -> Dict[str, Any]:
    """Prepare In-Distribution (ID) and Out-Of-Distribution (OOD) sets according to Section 7.3:
    - Training seen only on tenure <= train_tenure_max (e.g. <= 48 months).
    - ID test set: 20% stratified test split from tenure <= train_tenure_max.
    - OOD test set: held-out slice with tenure >= ood_tenure_min (e.g. >= 60 months).
    """
    preprocessor = ChurnPreprocessor()
    df_clean = preprocessor.clean_raw(df)

    y_full = (df_clean["Churn"] == "Yes").astype(int)
    X_full = df_clean.drop(columns=["Churn"])

    # Split into ID pool (tenure <= train_tenure_max) and OOD pool (tenure >= ood_tenure_min)
    id_mask = X_full["tenure"] <= train_tenure_max
    ood_mask = X_full["tenure"] >= ood_tenure_min

    X_id_pool = X_full[id_mask]
    y_id_pool = y_full[id_mask]

    X_ood_raw = X_full[ood_mask]
    y_ood = y_full[ood_mask]

    # Stratified split on ID pool
    X_train_raw, X_id_test_raw, y_train, y_id_test = train_test_split(
        X_id_pool, y_id_pool, test_size=test_size, stratify=y_id_pool, random_state=random_state
    )

    # Fit preprocessor only on ID train data
    preprocessor.fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_id_test = preprocessor.transform(X_id_test_raw)
    X_ood_test = preprocessor.transform(X_ood_raw)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_id_test": X_id_test,
        "y_id_test": y_id_test,
        "X_ood_test": X_ood_test,
        "y_ood_test": y_ood,
        "preprocessor": preprocessor,
        "n_train": len(X_train),
        "n_id_test": len(X_id_test),
        "n_ood_test": len(X_ood_test),
    }


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    df = load_raw_data()
    X_tr, X_te, y_tr, y_te, prep = prepare_train_test_data(df)
    print(f"X_train shape: {X_tr.shape}, X_test shape: {X_te.shape}")
    print(f"y_train churn rate: {y_tr.mean():.4f}, y_test churn rate: {y_te.mean():.4f}")
    print(f"Preprocessed features ({len(prep.feature_columns)}): {prep.feature_columns}")

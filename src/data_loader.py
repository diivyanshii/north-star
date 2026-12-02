"""Data loading and initial cleaning for Telco Customer Churn dataset."""

import os
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd


def load_raw_data(filepath: str = "data/Telco-Customer-Churn.csv") -> pd.DataFrame:
    """Load raw dataset from CSV file.
    
    Args:
        filepath: Path to Telco Customer Churn CSV file.
        
    Returns:
        pd.DataFrame: Loaded raw dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at {filepath}")
    df = pd.read_csv(filepath)
    return df


def clean_and_prepare_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw dataset according to Section 4 of project specification:
    1. Identifier removal: Drop customerID column.
    2. Numeric coercion: TotalCharges coerced to float, blanks imputed with median.
    
    Args:
        df: Raw DataFrame.
        
    Returns:
        Tuple of (Cleaned DataFrame, Metadata dictionary).
    """
    df_clean = df.copy()
    
    # 4.1 Identifier removal
    dropped_cols = []
    if "customerID" in df_clean.columns:
        df_clean.drop(columns=["customerID"], inplace=True)
        dropped_cols.append("customerID")
        
    # 4.2 Numeric coercion for TotalCharges
    total_charges_raw = df_clean["TotalCharges"].astype(str).str.strip()
    blank_mask = total_charges_raw == ""
    n_blanks = int(blank_mask.sum())
    
    # Coerce to numeric (empty strings become NaN)
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
    median_total_charges = float(df_clean["TotalCharges"].median())
    df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(median_total_charges)
    
    metadata = {
        "n_samples": int(len(df_clean)),
        "n_features_raw": int(df.shape[1]),
        "dropped_columns": dropped_cols,
        "n_total_charges_coerced": n_blanks,
        "total_charges_median": median_total_charges,
        "class_distribution": df_clean["Churn"].value_counts(normalize=True).to_dict() if "Churn" in df_clean.columns else {}
    }
    
    return df_clean, metadata


if __name__ == "__main__":
    raw_df = load_raw_data()
    cleaned_df, meta = clean_and_prepare_data(raw_df)
    print(f"Loaded {meta['n_samples']} rows, coerced {meta['n_total_charges_coerced']} blank TotalCharges entries.")
    print(f"Class distribution: {meta['class_distribution']}")

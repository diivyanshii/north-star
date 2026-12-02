"""Class balancing module implementing Section 5 of the project specification.
Applies SMOTE (Synthetic Minority Over-sampling Technique) strictly to the training set.
Also provides Random Oversampling for Falsification Criterion 2 (Section 10).
"""

from typing import Tuple, Dict, Any
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    k_neighbors: int = 5
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Apply SMOTE oversampling to training set only (Section 5).
    
    Synthesizes minority class instances:
    x_new = x_i + lambda * (x_zi - x_i), lambda ~ Uniform(0, 1)
    until P_train(y=1) = P_train(y=0) = 0.5.
    
    Args:
        X_train: Preprocessed training features.
        y_train: Training labels (0 = retained, 1 = churned).
        random_state: Reproducibility seed.
        k_neighbors: Number of nearest neighbors for SMOTE.
        
    Returns:
        Tuple of (X_resampled, y_resampled, metadata)
    """
    orig_counts = y_train.value_counts().to_dict()
    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    # Convert back to DataFrame/Series with identical columns/index naming
    X_res = pd.DataFrame(X_res, columns=X_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)

    res_counts = y_res.value_counts().to_dict()
    metadata = {
        "method": "SMOTE",
        "k_neighbors": k_neighbors,
        "n_samples_before": len(y_train),
        "n_samples_after": len(y_res),
        "class_counts_before": {int(k): int(v) for k, v in orig_counts.items()},
        "class_counts_after": {int(k): int(v) for k, v in res_counts.items()},
        "churn_ratio_before": float(orig_counts.get(1, 0) / len(y_train)),
        "churn_ratio_after": float(res_counts.get(1, 0) / len(y_res)),
    }

    return X_res, y_res, metadata


def apply_random_oversampling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Apply Random Oversampling to test Falsification Criterion 2 (Section 10).
    
    Checks if recall gains are specific to synthetic boundary construction or raw duplication.
    """
    orig_counts = y_train.value_counts().to_dict()
    ros = RandomOverSampler(random_state=random_state)
    X_res, y_res = ros.fit_resample(X_train, y_train)

    X_res = pd.DataFrame(X_res, columns=X_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)

    res_counts = y_res.value_counts().to_dict()
    metadata = {
        "method": "RandomOverSampler",
        "n_samples_before": len(y_train),
        "n_samples_after": len(y_res),
        "class_counts_before": {int(k): int(v) for k, v in orig_counts.items()},
        "class_counts_after": {int(k): int(v) for k, v in res_counts.items()},
        "churn_ratio_before": float(orig_counts.get(1, 0) / len(y_train)),
        "churn_ratio_after": float(res_counts.get(1, 0) / len(y_res)),
    }

    return X_res, y_res, metadata


def balance_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "smote",
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Unified balancer supporting SMOTE, RandomOverSampling, or None."""
    method_lower = method.lower()
    if method_lower == "smote":
        return apply_smote(X_train, y_train, random_state=random_state)
    elif method_lower in ("random", "ros", "random_oversampling"):
        return apply_random_oversampling(X_train, y_train, random_state=random_state)
    elif method_lower in ("none", "imbalanced"):
        counts = y_train.value_counts().to_dict()
        metadata = {
            "method": "None (Imbalanced)",
            "n_samples_before": len(y_train),
            "n_samples_after": len(y_train),
            "class_counts_before": {int(k): int(v) for k, v in counts.items()},
            "class_counts_after": {int(k): int(v) for k, v in counts.items()},
            "churn_ratio_before": float(counts.get(1, 0) / len(y_train)),
            "churn_ratio_after": float(counts.get(1, 0) / len(y_train)),
        }
        return X_train.copy(), y_train.copy(), metadata
    else:
        raise ValueError(f"Unknown balancing method: {method}. Choose from 'smote', 'random', 'none'.")

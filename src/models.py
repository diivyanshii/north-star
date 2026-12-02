"""Model selection and baseline comparison module (Section 6).
Implements:
6.1 Logistic Regression (baseline with L2 regularization)
6.2 Random Forest (T=100 decision trees, bootstrap, random feature subsets)
6.3 XGBoost (gradient-boosted ensemble with regularized objective)
Configured with n_jobs=1 to guarantee strictly minimal RAM footprint.
"""

import os
from typing import Dict, Any, Tuple
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def build_model(model_name: str, random_state: int = 42):
    """Instantiate classifier under matched compute budget (Remark 6.1).
    
    All estimators configure n_jobs=1 to maintain strict low memory consumption.
    """
    name_clean = model_name.strip().lower()

    if name_clean in ("logistic regression", "logreg", "lr"):
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state
        )
    elif name_clean in ("random forest", "rf"):
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1
        )
    elif name_clean in ("xgboost", "xgb"):
        return XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            gamma=0.1,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=1,
            eval_metric="logloss"
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}. Choose from 'Logistic Regression', 'Random Forest', 'XGBoost'.")


def train_single_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
):
    """Train a single model on provided training dataset."""
    model = build_model(model_name, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def train_and_save_all(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    output_dir: str = "models",
    file_prefix: str = ""
) -> Dict[str, Any]:
    """Train all 3 models on the training distribution and persist to disk.
    
    Args:
        X_train: Training features.
        y_train: Training target.
        output_dir: Directory where serialized model artifacts are saved.
        file_prefix: Optional prefix for filename (e.g., 'smote_', 'imbalanced_').
        
    Returns:
        Dictionary of trained model instances.
    """
    os.makedirs(output_dir, exist_ok=True)
    models = {}

    configs = [
        ("Logistic Regression", "logistic_regression.joblib"),
        ("Random Forest", "random_forest.joblib"),
        ("XGBoost", "xgboost.joblib"),
    ]

    for display_name, fname in configs:
        model = train_single_model(display_name, X_train, y_train)
        models[display_name] = model

        save_name = f"{file_prefix}{fname}" if file_prefix else fname
        save_path = os.path.join(output_dir, save_name)
        joblib.dump(model, save_path)

    return models


def load_model_artifact(filepath: str):
    """Load serialized model artifact."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at {filepath}")
    return joblib.load(filepath)

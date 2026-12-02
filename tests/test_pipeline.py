"""Automated unit and integration tests for Telco Churn Prediction pipeline."""

import os
import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_raw_data, clean_and_prepare_data
from src.preprocessor import (
    ChurnPreprocessor,
    prepare_train_test_data,
    prepare_ood_generalization_split,
)
from src.class_balancer import balance_training_data, apply_smote, apply_random_oversampling
from src.models import build_model, train_single_model
from src.evaluate import (
    evaluate_model_performance,
    compute_generalization_gap,
    extract_feature_importances,
    check_falsification_criteria,
)


@pytest.fixture(scope="session")
def raw_data():
    """Load raw dataset once for test session."""
    return load_raw_data("data/Telco-Customer-Churn.csv")


@pytest.fixture(scope="session")
def cleaned_data(raw_data):
    """Clean data once for test session."""
    df, _ = clean_and_prepare_data(raw_data)
    return df


def test_data_loader(raw_data, cleaned_data):
    """Test raw data loading and cleaning (Section 4.1, 4.2)."""
    assert len(raw_data) == 7043
    assert "customerID" in raw_data.columns
    assert "customerID" not in cleaned_data.columns
    assert cleaned_data["TotalCharges"].dtype in [np.float64, float]
    assert cleaned_data["TotalCharges"].isnull().sum() == 0


def test_preprocessor(cleaned_data):
    """Test preprocessing encoding and standardization (Section 4.3, 4.4)."""
    X_train, X_test, y_train, y_test, prep = prepare_train_test_data(
        cleaned_data, test_size=0.2, random_state=42, save_preprocessor=False
    )
    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert X_train.shape[1] == 30
    assert X_test.shape[1] == 30
    assert prep.is_fitted

    # Check scaling of numeric columns (mean ~ 0, std ~ 1 on train)
    assert abs(X_train["tenure"].mean()) < 1e-2
    assert abs(X_train["MonthlyCharges"].mean()) < 1e-2
    assert abs(X_train["TotalCharges"].mean()) < 1e-2


def test_class_balancer(cleaned_data):
    """Test SMOTE balancing on training set (Section 5)."""
    X_train, _, y_train, _, _ = prepare_train_test_data(
        cleaned_data, test_size=0.2, random_state=42, save_preprocessor=False
    )
    X_smote, y_smote, meta = apply_smote(X_train, y_train, random_state=42)
    assert len(X_smote) == len(y_smote)
    assert meta["churn_ratio_after"] == 0.5
    assert y_smote.value_counts()[0] == y_smote.value_counts()[1]

    # Test Random Oversampling
    X_ros, y_ros, meta_ros = apply_random_oversampling(X_train, y_train, random_state=42)
    assert len(X_ros) == len(y_ros)
    assert meta_ros["churn_ratio_after"] == 0.5


def test_model_training_and_evaluation(cleaned_data):
    """Test model training and evaluation protocol (Section 6, 7)."""
    X_train, X_test, y_train, y_test, prep = prepare_train_test_data(
        cleaned_data, test_size=0.2, random_state=42, save_preprocessor=False
    )
    X_sm, y_sm, _ = apply_smote(X_train, y_train, random_state=42)

    # Train fast small instances
    lr = train_single_model("Logistic Regression", X_sm, y_sm)
    rf = train_single_model("Random Forest", X_sm, y_sm)
    xgb = train_single_model("XGBoost", X_sm, y_sm)

    for model in [lr, rf, xgb]:
        res = evaluate_model_performance(model, X_test, y_test)
        assert 0.0 <= res["recall"] <= 1.0
        assert 0.5 <= res["roc_auc"] <= 1.0
        assert 0.0 <= res["accuracy"] <= 1.0
        assert "TN" in res["confusion_matrix"]
        assert "TP" in res["confusion_matrix"]


def test_generalization_gap(cleaned_data):
    """Test Generalization Gap calculation (Section 7.3, Equation 3)."""
    ood = prepare_ood_generalization_split(cleaned_data, train_tenure_max=48, ood_tenure_min=60, random_state=42)
    X_sm, y_sm, _ = apply_smote(ood["X_train"], ood["y_train"], random_state=42)

    base_model = train_single_model("Logistic Regression", X_sm, y_sm)
    xgb_model = train_single_model("XGBoost", X_sm, y_sm)

    gap = compute_generalization_gap(
        base_model,
        xgb_model,
        ood["X_id_test"],
        ood["y_id_test"],
        ood["X_ood_test"],
        ood["y_ood_test"]
    )
    assert "delta_gen" in gap
    assert isinstance(gap["delta_gen"], float)
    assert "hypothesis_supported_by_gap" in gap


def test_preprocessor_inference_pipeline(cleaned_data):
    """Test single customer inference flow through preprocessor."""
    prep = ChurnPreprocessor.load("models/preprocessor.joblib")
    xgb = train_single_model("XGBoost", prep.transform(cleaned_data.head(50)), (cleaned_data["Churn"].head(50) == "Yes").astype(int))

    sample_input = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 255.0
    }])

    X_tf = prep.transform(sample_input)
    assert X_tf.shape == (1, 30)
    prob = xgb.predict_proba(X_tf)[0, 1]
    assert 0.0 <= prob <= 1.0

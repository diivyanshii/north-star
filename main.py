"""Master pipeline orchestrator for Statistical Machine Learning Lab - Project Milestone 2.
Executes end-to-end:
1. Data loading and cleaning (Section 4.1, 4.2)
2. Exploratory Data Analysis & figure generation (Section 3)
3. 80/20 Stratified train/test split & feature scaling (Section 4.3, 4.4)
4. SMOTE balancing on training set only (Section 5)
5. Model training: Logistic Regression, Random Forest, XGBoost (Section 6)
6. Evaluation: Recall, ROC-AUC, Confusion Matrix, Generalization Gap (Section 7)
7. Falsification criteria testing (Section 10)
8. Model persistence and technical report generation
Strictly configured for low memory consumption (n_jobs=1, gc tracking).
"""

import os
import sys
import json
import gc
import pandas as pd

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_raw_data, clean_and_prepare_data
from src.eda import run_eda
from src.preprocessor import (
    prepare_train_test_data,
    prepare_ood_generalization_split,
    ChurnPreprocessor,
)
from src.class_balancer import balance_training_data
from src.models import train_and_save_all, train_single_model
from src.evaluate import (
    evaluate_model_performance,
    compute_generalization_gap,
    extract_feature_importances,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_feature_importance_chart,
    check_falsification_criteria,
    generate_evaluation_markdown,
)


def run_complete_pipeline():
    print("======================================================================")
    print(" Statistical Machine Learning Lab - Project Milestone 2 Pipeline")
    print(" Student: Divyanshi Singh (S25CSEU0530)")
    print("======================================================================\n")

    # Step 1: Load and clean raw data
    print("[1/7] Loading and preparing raw Telco Customer Churn data...")
    raw_df = load_raw_data("data/Telco-Customer-Churn.csv")
    cleaned_df, cleaning_meta = clean_and_prepare_data(raw_df)
    print(f"      Rows: {cleaning_meta['n_samples']}, Churn Rate: {cleaning_meta['class_distribution'].get('Yes', 0):.2%}")
    print(f"      Coerced blanks in TotalCharges: {cleaning_meta['n_total_charges_coerced']}")

    # Step 2: Exploratory Data Analysis
    print("\n[2/7] Running Exploratory Data Analysis & generating visual reports...")
    eda_stats = run_eda(cleaned_df, output_dir="reports/figures")
    print("      Generated: eda_univariate_distributions.png, eda_bivariate_churn_rates.png, eda_correlation_matrix.png")

    # Step 3: Stratified Preprocessing & Splitting (80/20)
    print("\n[3/7] Preprocessing and executing 80/20 stratified train/test split...")
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_data(
        cleaned_df, test_size=0.20, random_state=42, save_preprocessor=True
    )
    print(f"      Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    print(f"      Features engineered: {X_train.shape[1]}")

    # Step 4: Class Balancing (SMOTE on training set only)
    print("\n[4/7] Applying SMOTE to training partition (Test set untouched)...")
    X_train_smote, y_train_smote, smote_meta = balance_training_data(
        X_train, y_train, method="smote", random_state=42
    )
    print(f"      Training size before SMOTE: {smote_meta['n_samples_before']} (Minority ratio: {smote_meta['churn_ratio_before']:.2%})")
    print(f"      Training size after SMOTE:  {smote_meta['n_samples_after']} (Minority ratio: {smote_meta['churn_ratio_after']:.2%})")

    # Also balance with Random Oversampling for Falsification Criterion 2
    X_train_ros, y_train_ros, _ = balance_training_data(X_train, y_train, method="random", random_state=42)

    # Step 5: Model Training under matched compute budget (Remark 6.1)
    print("\n[5/7] Training classification models (LogReg, Random Forest, XGBoost)...")
    print("      Training SMOTE-balanced models...")
    smote_models = train_and_save_all(X_train_smote, y_train_smote, output_dir="models", file_prefix="")

    print("      Training Imbalanced baseline models (for ablation)...")
    imb_models = train_and_save_all(X_train, y_train, output_dir="models", file_prefix="imbalanced_")

    print("      Training Random Oversampling models (for Falsification test)...")
    ros_models = train_and_save_all(X_train_ros, y_train_ros, output_dir="models", file_prefix="ros_")

    # Step 6: Evaluation Protocol (Section 7)
    print("\n[6/7] Evaluating test set performances across models & balancing regimes...")
    smote_eval = {}
    imb_eval = {}
    ros_eval = {}

    for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
        smote_eval[name] = evaluate_model_performance(smote_models[name], X_test, y_test)
        imb_eval[name] = evaluate_model_performance(imb_models[name], X_test, y_test)
        ros_eval[name] = evaluate_model_performance(ros_models[name], X_test, y_test)

    print("\n      --- Primary Test Results (SMOTE Balanced) ---")
    for name, res in smote_eval.items():
        print(f"      {name:<20}: Recall={res['recall']:.2%} | ROC-AUC={res['roc_auc']:.4f} | F1={res['f1']:.4f} | Acc={res['accuracy']:.2%}")

    # Generalization Gap Analysis (Section 7.3)
    print("\n      Evaluating Generalization Gap (Equation 3: ID vs OOD tenure)...")
    ood_data = prepare_ood_generalization_split(cleaned_df, train_tenure_max=48, ood_tenure_min=60, random_state=42)
    # Train baseline and XGBoost on ID training slice with SMOTE
    X_id_tr_sm, y_id_tr_sm, _ = balance_training_data(ood_data["X_train"], ood_data["y_train"], method="smote")
    base_id_model = train_single_model("Logistic Regression", X_id_tr_sm, y_id_tr_sm)
    xgb_id_model = train_single_model("XGBoost", X_id_tr_sm, y_id_tr_sm)

    gen_gap = compute_generalization_gap(
        base_id_model,
        xgb_id_model,
        ood_data["X_id_test"],
        ood_data["y_id_test"],
        ood_data["X_ood_test"],
        ood_data["y_ood_test"]
    )
    print(f"      Baseline Degradation Gap: {gen_gap['baseline_gap']:.4f}")
    print(f"      XGBoost Degradation Gap:  {gen_gap['xgboost_gap']:.4f}")
    print(f"      Generalization Gap Delta_gen: {gen_gap['delta_gen']:.4f} (Hypothesis Supported: {gen_gap['hypothesis_supported_by_gap']})")

    # Feature Importance (Section 7.4)
    print("\n      Extracting feature importances...")
    df_imp = extract_feature_importances(
        smote_models["XGBoost"],
        smote_models["Random Forest"],
        smote_models["Logistic Regression"],
        preprocessor.feature_columns
    )
    print(f"      Top 3 features: {list(df_imp['feature'].head(3))}")

    # Section 10: Falsification Criteria Check
    falsification = check_falsification_criteria(smote_eval, ros_eval, imb_eval, gen_gap, df_imp)

    # Step 7: Persist figures and reports
    print("\n[7/7] Rendering evaluation figures & compiling formal Markdown report...")
    plot_confusion_matrices(smote_eval, output_path="reports/figures/confusion_matrices.png")
    plot_roc_curves(smote_eval, output_path="reports/figures/roc_curves.png")
    plot_feature_importance_chart(df_imp, output_path="reports/figures/feature_importance.png")

    # Save complete metrics json (sanitize arrays for clean json)
    clean_metrics = {
        "smote_results": {k: {m: v for m, v in vals.items() if m not in ("y_true", "y_pred", "y_prob")} for k, vals in smote_eval.items()},
        "imbalanced_results": {k: {m: v for m, v in vals.items() if m not in ("y_true", "y_pred", "y_prob")} for k, vals in imb_eval.items()},
        "ros_results": {k: {m: v for m, v in vals.items() if m not in ("y_true", "y_pred", "y_prob")} for k, vals in ros_eval.items()},
        "generalization_gap": gen_gap,
        "falsification_analysis": falsification,
        "top_features": df_imp.head(10).to_dict(orient="records")
    }

    with open("reports/evaluation_metrics.json", "w") as f:
        json.dump(clean_metrics, f, indent=2)

    generate_evaluation_markdown(
        smote_eval,
        ros_eval,
        imb_eval,
        gen_gap,
        falsification,
        df_imp,
        output_path="reports/model_evaluation_report.md"
    )

    # Force free any unneeded memory
    gc.collect()

    print("\n======================================================================")
    print(" Pipeline Execution Finished Successfully!")
    print(" Artifacts Created:")
    print("  - Models:            models/ (preprocessor, logreg, rf, xgboost)")
    print("  - Figures:           reports/figures/ (EDA, Confusion Matrix, ROC, Features)")
    print("  - Metrics JSON:      reports/evaluation_metrics.json")
    print("  - Markdown Report:   reports/model_evaluation_report.md")
    print("======================================================================\n")


if __name__ == "__main__":
    run_complete_pipeline()

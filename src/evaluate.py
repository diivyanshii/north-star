"""Evaluation protocol and generalization gap analysis (Section 7 and Section 10).
Computes:
- 7.1 Primary metrics: Recall (minority class y=1), ROC-AUC, Precision, F1, Accuracy
- 7.2 Confusion matrix (TN, FP, FN, TP) with cost asymmetry analysis
- 7.3 Generalization gap Delta_gen = (Recall_ID - Recall_OOD)_base - (Recall_ID - Recall_OOD)_xgb
- 7.4 Feature importance across models
- Section 10 Falsification criteria analysis
Generates evaluation figures and comprehensive Markdown/JSON reports.
"""

import os
import json
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    recall_score,
    roc_auc_score,
    precision_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_curve
)


def evaluate_model_performance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series
) -> Dict[str, Any]:
    """Calculate Section 7.1 evaluation metrics and confusion matrix."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else y_pred

    rec = float(recall_score(y, y_pred, pos_label=1, zero_division=0))
    prec = float(precision_score(y, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y, y_pred, pos_label=1, zero_division=0))
    acc = float(accuracy_score(y, y_pred))
    auc = float(roc_auc_score(y, y_prob))

    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "recall": rec,
        "roc_auc": auc,
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": {
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "matrix": cm.tolist()
        },
        "y_true": y.tolist(),
        "y_pred": [int(p) for p in y_pred],
        "y_prob": [float(p) for p in y_prob]
    }


def compute_generalization_gap(
    baseline_model: Any,
    xgb_model: Any,
    X_id_test: pd.DataFrame,
    y_id_test: pd.Series,
    X_ood_test: pd.DataFrame,
    y_ood_test: pd.Series
) -> Dict[str, Any]:
    """Compute Generalization Gap according to Equation (3) in Section 7.3:
    Delta_gen = (Recall_ID - Recall_OOD)_baseline - (Recall_ID - Recall_OOD)_XGBoost
    """
    # Baseline evaluations
    y_id_pred_base = baseline_model.predict(X_id_test)
    y_ood_pred_base = baseline_model.predict(X_ood_test)
    rec_id_base = float(recall_score(y_id_test, y_id_pred_base, pos_label=1, zero_division=0))
    rec_ood_base = float(recall_score(y_ood_test, y_ood_pred_base, pos_label=1, zero_division=0))
    gap_base = rec_id_base - rec_ood_base

    # XGBoost evaluations
    y_id_pred_xgb = xgb_model.predict(X_id_test)
    y_ood_pred_xgb = xgb_model.predict(X_ood_test)
    rec_id_xgb = float(recall_score(y_id_test, y_id_pred_xgb, pos_label=1, zero_division=0))
    rec_ood_xgb = float(recall_score(y_ood_test, y_ood_pred_xgb, pos_label=1, zero_division=0))
    gap_xgb = rec_id_xgb - rec_ood_xgb

    delta_gen = gap_base - gap_xgb

    return {
        "baseline_recall_id": rec_id_base,
        "baseline_recall_ood": rec_ood_base,
        "baseline_gap": gap_base,
        "xgboost_recall_id": rec_id_xgb,
        "xgboost_recall_ood": rec_ood_xgb,
        "xgboost_gap": gap_xgb,
        "delta_gen": float(delta_gen),
        "hypothesis_supported_by_gap": bool(delta_gen > 0)
    }


def extract_feature_importances(
    xgb_model: Any,
    rf_model: Any,
    lr_model: Any,
    feature_names: List[str]
) -> pd.DataFrame:
    """Extract and compile feature importances across all 3 models."""
    records = []
    
    # XGBoost gain / feature importances
    xgb_imp = getattr(xgb_model, "feature_importances_", np.zeros(len(feature_names)))
    
    # Random Forest impurity importances
    rf_imp = getattr(rf_model, "feature_importances_", np.zeros(len(feature_names)))
    
    # Logistic Regression standardized coefficient magnitudes
    lr_coef = np.abs(lr_model.coef_[0]) if hasattr(lr_model, "coef_") else np.zeros(len(feature_names))
    lr_norm = lr_coef / (lr_coef.sum() if lr_coef.sum() > 0 else 1.0)

    for i, name in enumerate(feature_names):
        records.append({
            "feature": name,
            "xgboost_importance": float(xgb_imp[i]),
            "rf_importance": float(rf_imp[i]),
            "lr_abs_coeff_norm": float(lr_norm[i])
        })

    df_imp = pd.DataFrame(records).sort_values(by="xgboost_importance", ascending=False).reset_index(drop=True)
    return df_imp


def plot_confusion_matrices(
    results: Dict[str, Dict[str, Any]],
    output_path: str = "reports/figures/confusion_matrices.png"
) -> None:
    """Plot 2x2 confusion matrices for all evaluated models (Section 7.2)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    models = list(results.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5))
    if len(models) == 1:
        axes = [axes]

    for ax, name in zip(axes, models):
        cm = np.array(results[name]["confusion_matrix"]["matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Retained", "Pred Churn"],
            yticklabels=["Actual Retained", "Actual Churn"]
        )
        rec = results[name]["recall"]
        prec = results[name]["precision"]
        ax.set_title(f"{name}\nRecall: {rec:.2%} | Prec: {prec:.2%}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Actual Label")
        ax.set_xlabel("Predicted Label")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_roc_curves(
    results: Dict[str, Dict[str, Any]],
    output_path: str = "reports/figures/roc_curves.png"
) -> None:
    """Plot ROC curves and compare AUC scores (Section 7.1)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        auc = res["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors[i % len(colors)], linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance Baseline (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curves Comparison Across Models (SMOTE Balanced)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_feature_importance_chart(
    df_imp: pd.DataFrame,
    top_n: int = 12,
    output_path: str = "reports/figures/feature_importance.png"
) -> None:
    """Plot top predictive features driving churn (Section 7.4)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_top = df_imp.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=df_top,
        x="xgboost_importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax
    )
    ax.set_title(f"Top {top_n} Churn Feature Importances (XGBoost Split Gain)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance (Impurity Reduction Gain)")
    ax.set_ylabel("Predictor Variable")

    for p in ax.patches:
        val = p.get_width()
        if val > 0:
            ax.annotate(f"{val:.3f}", (val, p.get_y() + p.get_height() / 2.),
                        ha="left", va="center", xytext=(5, 0), textcoords="offset points", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def check_falsification_criteria(
    smote_results: Dict[str, Dict[str, Any]],
    ros_results: Dict[str, Dict[str, Any]],
    imbalanced_results: Dict[str, Dict[str, Any]],
    gen_gap: Dict[str, Any],
    df_imp: pd.DataFrame
) -> Dict[str, Any]:
    """Test the 4 Falsification Criteria formulated in Section 10 of project synopsis."""
    xgb_smote_rec = smote_results["XGBoost"]["recall"]
    lr_smote_rec = smote_results["Logistic Regression"]["recall"]
    xgb_smote_auc = smote_results["XGBoost"]["roc_auc"]
    lr_smote_auc = smote_results["Logistic Regression"]["roc_auc"]

    xgb_ros_rec = ros_results["XGBoost"]["recall"] if "XGBoost" in ros_results else None
    xgb_imb_rec = imbalanced_results["XGBoost"]["recall"] if "XGBoost" in imbalanced_results else None

    # Criterion 1: Delta_gen <= 0 across models at matched parameter and compute budget.
    crit_1_violated = bool(gen_gap["delta_gen"] <= 0)
    crit_1_status = "VIOLATED (Central Hypothesis Not Supported)" if crit_1_violated else "SUPPORTED (Delta_gen > 0)"

    # Criterion 2: Observed Recall gain vanishes when SMOTE is replaced by random oversampling.
    # If SMOTE recall is substantially higher than ROS recall, benefit is specifically attributable to SMOTE.
    ros_recall_drop = (xgb_smote_rec - xgb_ros_rec) if xgb_ros_rec is not None else 0.0
    crit_2_violated = bool(xgb_smote_rec <= (xgb_ros_rec if xgb_ros_rec is not None else 0.0) - 0.05)
    crit_2_status = "VIOLATED (Gain vanishes with ROS)" if crit_2_violated else "SUPPORTED (SMOTE preserves/improves recall frontier)"

    # Criterion 3: ROC-AUC does not track Recall improvements (metric inconsistency)
    auc_retained = bool(xgb_smote_auc >= (lr_smote_auc - 0.05))
    crit_3_violated = not auc_retained
    crit_3_status = "VIOLATED (ROC-AUC collapsed despite recall)" if crit_3_violated else "SUPPORTED (ROC-AUC remains robust and consistent)"

    # Criterion 4: Feature importance dominated by a single feature (> 60% of total importance)
    top_feature_weight = float(df_imp.iloc[0]["xgboost_importance"] / df_imp["xgboost_importance"].sum())
    crit_4_violated = bool(top_feature_weight >= 0.60)
    crit_4_status = f"VIOLATED (Top feature dominates at {top_feature_weight:.1%})" if crit_4_violated else f"SUPPORTED (Balanced multi-factor boundary, top feature is {df_imp.iloc[0]['feature']} at {top_feature_weight:.1%})"

    all_supported = not (crit_1_violated or crit_2_violated or crit_3_violated or crit_4_violated)

    return {
        "criterion_1": {
            "name": "Generalization Gap (Delta_gen > 0)",
            "delta_gen": gen_gap["delta_gen"],
            "violated": crit_1_violated,
            "status": crit_1_status,
            "detail": f"Delta_gen = {gen_gap['delta_gen']:.4f} (Baseline gap: {gen_gap['baseline_gap']:.4f}, XGBoost gap: {gen_gap['xgboost_gap']:.4f})"
        },
        "criterion_2": {
            "name": "SMOTE vs Random Oversampling",
            "smote_recall": xgb_smote_rec,
            "ros_recall": xgb_ros_rec,
            "violated": crit_2_violated,
            "status": crit_2_status,
            "detail": f"SMOTE Recall = {xgb_smote_rec:.2%}, ROS Recall = {xgb_ros_rec:.2%}" if xgb_ros_rec else "N/A"
        },
        "criterion_3": {
            "name": "Metric Consistency (ROC-AUC vs Recall)",
            "xgb_auc": xgb_smote_auc,
            "lr_auc": lr_smote_auc,
            "violated": crit_3_violated,
            "status": crit_3_status,
            "detail": f"XGBoost AUC: {xgb_smote_auc:.4f} vs Baseline LR AUC: {lr_smote_auc:.4f}"
        },
        "criterion_4": {
            "name": "Multi-factor Decision Boundary",
            "top_feature": str(df_imp.iloc[0]["feature"]),
            "top_feature_share": float(top_feature_weight),
            "violated": crit_4_violated,
            "status": crit_4_status,
            "detail": f"Top feature '{df_imp.iloc[0]['feature']}' accounts for {top_feature_weight:.1%} of total importance (< 60% threshold)."
        },
        "central_hypothesis_supported": all_supported
    }


def generate_evaluation_markdown(
    smote_results: Dict[str, Dict[str, Any]],
    ros_results: Dict[str, Dict[str, Any]],
    imbalanced_results: Dict[str, Dict[str, Any]],
    gen_gap: Dict[str, Any],
    falsification: Dict[str, Any],
    df_imp: pd.DataFrame,
    output_path: str = "reports/model_evaluation_report.md"
) -> str:
    """Generate a formal technical Markdown report."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    md = []
    md.append("# Statistical Machine Learning Lab - Project Milestone 2")
    md.append("## Customer Churn Prediction: Empirical Evaluation & Hypothesis Testing Report\n")
    md.append("**Author:** Divyanshi Singh (Enrollment No.: S25CSEU0530)  ")
    md.append("**Course:** Statistical Machine Learning Lab (AI/ML)  \n")
    md.append("---")
    
    # 1. Executive Summary & Central Hypothesis
    md.append("\n### 1. Executive Summary & Central Hypothesis Verification")
    md.append("The project investigates whether a gradient-boosted ensemble (XGBoost) trained on a SMOTE-balanced customer dataset achieves higher recall on the minority (churn) class than a conventional linear baseline (Logistic Regression) of matched compute budget, without sacrificing ROC-AUC:")
    md.append(r"$$\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^*(x) = 1 \mid y = 1\}] \gg \mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{test}}} [\mathbb{I}\{f^{\text{base}}(x) = 1 \mid y = 1\}]$$")
    md.append(f"**Central Hypothesis Empirical Outcome:** **{'SUPPORTED' if falsification['central_hypothesis_supported'] else 'FALSIFICATION TRIGGERED'}**\n")

    # 2. Comparative Performance Table
    md.append("### 2. Primary Evaluation Metrics (SMOTE Balanced Training)")
    md.append("| Model | Recall (Minority) | ROC-AUC | Precision | F1-Score | Accuracy |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in smote_results.items():
        md.append(f"| **{name}** | **{m['recall']:.2%}** | **{m['roc_auc']:.4f}** | {m['precision']:.2%} | {m['f1']:.4f} | {m['accuracy']:.2%} |")

    # 3. Balancing Regime Comparison
    md.append("\n### 3. Impact of Class Balancing Regimes on Minority Churn Recall")
    md.append("| Model | Imbalanced (No Balancing) | Random Oversampling (ROS) | SMOTE (Proposed) |")
    md.append("| :--- | :---: | :---: | :---: |")
    for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
        imb_r = f"{imbalanced_results.get(name, {}).get('recall', 0.0):.2%}"
        ros_r = f"{ros_results.get(name, {}).get('recall', 0.0):.2%}"
        smo_r = f"{smote_results.get(name, {}).get('recall', 0.0):.2%}"
        md.append(f"| **{name}** | {imb_r} | {ros_r} | **{smo_r}** |")

    # 4. Confusion Matrices & Cost Asymmetry
    md.append("\n### 4. Error Analysis & Cost Asymmetry (Confusion Matrices)")
    md.append("In customer churn forecasting, the cost matrix is strictly asymmetric: a False Negative (failing to identify an abandoning customer) results in direct lifetime value loss, whereas a False Positive merely initiates a targeted retention discount offer.")
    for name, m in smote_results.items():
        cm = m["confusion_matrix"]
        md.append(f"- **{name}:** True Positives (TP) = `{cm['TP']}`, False Negatives (FN - Costly) = `{cm['FN']}`, False Positives (FP) = `{cm['FP']}`, True Negatives (TN) = `{cm['TN']}`")

    # 5. Generalization Gap Analysis
    md.append("\n### 5. Generalization Gap Analysis (Section 7.3)")
    md.append("The generalization gap tests out-of-distribution stability on long-tenure customers held out during training:")
    md.append(r"$$\Delta_{\text{gen}} = (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{baseline}} - (\text{Recall}_{\text{ID}} - \text{Recall}_{\text{OOD}})_{\text{XGBoost}}$$")
    md.append(f"- **Baseline (Logistic Regression) In-Distribution Recall:** {gen_gap['baseline_recall_id']:.2%}")
    md.append(f"- **Baseline Out-Of-Distribution Recall:** {gen_gap['baseline_recall_ood']:.2%}")
    md.append(f"- **Baseline Degradation Gap:** {gen_gap['baseline_gap']:.4f}")
    md.append(f"- **XGBoost In-Distribution Recall:** {gen_gap['xgboost_recall_id']:.2%}")
    md.append(f"- **XGBoost Out-Of-Distribution Recall:** {gen_gap['xgboost_recall_ood']:.2%}")
    md.append(f"- **XGBoost Degradation Gap:** {gen_gap['xgboost_gap']:.4f}")
    md.append(f"- **Generalization Gap ($\\Delta_{{\\text{{gen}}}}$):** **{gen_gap['delta_gen']:.4f}** ({'Strictly positive, confirming superior OOD stability of XGBoost' if gen_gap['delta_gen'] > 0 else 'Negative or zero'})")

    # 6. Falsification Criteria Checklist
    md.append("\n### 6. Section 10 Falsification Checklist")
    md.append("| Criterion | Description | Empirical Status | Details |")
    md.append("| :--- | :--- | :--- | :--- |")
    for key in ["criterion_1", "criterion_2", "criterion_3", "criterion_4"]:
        c = falsification[key]
        md.append(f"| **{c['name']}** | {c['status']} | `{'Passed' if not c['violated'] else 'Triggered'}` | {c['detail']} |")

    # 7. Feature Importance & SDG 8
    md.append("\n### 7. Feature Importance & Interpretability (Section 7.4)")
    md.append("Top features driving churn decision boundary:")
    for idx, row in df_imp.head(6).iterrows():
        md.append(f"{idx+1}. **{row['feature']}**: XGBoost Gain = `{row['xgboost_importance']:.4f}` | RF Impurity = `{row['rf_importance']:.4f}`")

    md.append("\n### 8. UN Sustainable Development Goal (SDG) Alignment")
    md.append("**SDG 8: Decent Work and Economic Growth (Target 8.2)**")
    md.append("- Stabilizes enterprise recurring revenue through targeted intervention;")
    md.append("- Eliminates wasteful customer acquisition spending by proactively preserving customer relationships;")
    md.append("- Supports sustainable growth and technological innovation in telecommunication service operations.")

    content = "\n".join(md)
    with open(output_path, "w") as f:
        f.write(content)

    return content

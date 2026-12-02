"""Exploratory Data Analysis (EDA) module for Telco Customer Churn."""

import os
import json
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute empirical findings and statistical summaries as specified in Section 3 of PDF."""
    df_eda = df.copy()
    
    # Binary target encoding for EDA calculations
    target = (df_eda["Churn"] == "Yes").astype(int)
    df_eda["Churn_Binary"] = target
    
    # Contract Churn Rates
    contract_churn = df_eda.groupby("Contract")["Churn_Binary"].agg(["mean", "count"]).to_dict(orient="index")
    
    # Internet Service Churn Rates
    internet_churn = df_eda.groupby("InternetService")["Churn_Binary"].agg(["mean", "count"]).to_dict(orient="index")
    
    # Tech Support Churn Rates
    tech_churn = df_eda.groupby("TechSupport")["Churn_Binary"].agg(["mean", "count"]).to_dict(orient="index")
    
    # Tenure brackets
    df_eda["Tenure_Group"] = pd.cut(
        df_eda["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["<6 months", "6-12 months", "12-24 months", "24-48 months", ">48 months"]
    )
    tenure_churn = df_eda.groupby("Tenure_Group", observed=False)["Churn_Binary"].agg(["mean", "count"]).to_dict(orient="index")
    
    # Numerical correlations
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn_Binary"]
    corr_matrix = df_eda[num_cols].corr().to_dict()
    
    summary = {
        "dataset_shape": list(df.shape),
        "overall_churn_rate": float(target.mean()),
        "contract_churn_rates": {k: float(v["mean"]) for k, v in contract_churn.items()},
        "internet_churn_rates": {k: float(v["mean"]) for k, v in internet_churn.items()},
        "tech_support_churn_rates": {k: float(v["mean"]) for k, v in tech_churn.items()},
        "tenure_group_churn_rates": {str(k): float(v["mean"]) for k, v in tenure_churn.items()},
        "correlations": {
            col: {k: float(v) for k, v in corr_matrix[col].items()} for col in num_cols
        }
    }
    
    return summary


def generate_eda_figures(df: pd.DataFrame, output_dir: str = "reports/figures") -> None:
    """Generate high-resolution EDA figures and save to reports/figures/."""
    os.makedirs(output_dir, exist_ok=True)
    df_eda = df.copy()
    target = (df_eda["Churn"] == "Yes").astype(int)
    df_eda["Churn_Binary"] = target
    
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # Figure 1: Univariate Distributions
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Univariate Analysis: Numerical & Key Categorical Distributions", fontsize=16, fontweight="bold")
    
    # Tenure
    sns.histplot(df_eda["tenure"], kde=True, ax=axes[0, 0], color="#2b5c8f", bins=30)
    axes[0, 0].set_title("Customer Tenure Distribution (Months)")
    axes[0, 0].set_xlabel("Tenure (Months)")
    axes[0, 0].set_ylabel("Customer Count")
    
    # Monthly Charges
    sns.histplot(df_eda["MonthlyCharges"], kde=True, ax=axes[0, 1], color="#38908f", bins=30)
    axes[0, 1].set_title("Monthly Charges Distribution ($)")
    axes[0, 1].set_xlabel("Monthly Charges ($)")
    axes[0, 1].set_ylabel("Customer Count")
    
    # Total Charges
    sns.histplot(df_eda["TotalCharges"], kde=True, ax=axes[0, 2], color="#b3541e", bins=30)
    axes[0, 2].set_title("Total Charges Distribution ($)")
    axes[0, 2].set_xlabel("Total Charges ($)")
    axes[0, 2].set_ylabel("Customer Count")
    
    # Contract Type
    sns.countplot(data=df_eda, x="Contract", hue="Contract", ax=axes[1, 0], palette="Blues", legend=False)
    axes[1, 0].set_title("Contract Type Counts")
    axes[1, 0].set_xlabel("Contract Type")
    axes[1, 0].set_ylabel("Customer Count")
    
    # Internet Service
    sns.countplot(data=df_eda, x="InternetService", hue="InternetService", ax=axes[1, 1], palette="crest", legend=False)
    axes[1, 1].set_title("Internet Service Counts")
    axes[1, 1].set_xlabel("Internet Service")
    axes[1, 1].set_ylabel("Customer Count")
    
    # Payment Method
    sns.countplot(data=df_eda, x="PaymentMethod", hue="PaymentMethod", ax=axes[1, 2], palette="Oranges", legend=False)
    axes[1, 2].set_title("Payment Method Counts")
    axes[1, 2].set_xlabel("Payment Method")
    axes[1, 2].tick_params(axis="x", rotation=30)
    axes[1, 2].set_ylabel("Customer Count")
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(os.path.join(output_dir, "eda_univariate_distributions.png"), dpi=300)
    plt.close(fig)
    
    # Figure 2: Bivariate Churn Rates
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Bivariate Analysis: Churn Rate Conditioned on Key Features (P(y=1|X=c))", fontsize=16, fontweight="bold")
    
    # Churn by Contract
    contract_rates = df_eda.groupby("Contract")["Churn_Binary"].mean().reset_index()
    sns.barplot(data=contract_rates, x="Contract", y="Churn_Binary", hue="Contract", ax=axes[0, 0], palette="Blues", legend=False)
    axes[0, 0].set_title("Churn Rate by Contract Type")
    axes[0, 0].set_ylabel("Churn Probability P(y=1)")
    axes[0, 0].set_ylim(0, 0.6)
    for p in axes[0, 0].patches:
        axes[0, 0].annotate(f"{p.get_height():.2%}", (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='center', xytext=(0, 7), textcoords='offset points', fontweight='bold')
        
    # Churn by Internet Service
    internet_rates = df_eda.groupby("InternetService")["Churn_Binary"].mean().reset_index()
    sns.barplot(data=internet_rates, x="InternetService", y="Churn_Binary", hue="InternetService", ax=axes[0, 1], palette="Reds", legend=False)
    axes[0, 1].set_title("Churn Rate by Internet Service")
    axes[0, 1].set_ylabel("Churn Probability P(y=1)")
    axes[0, 1].set_ylim(0, 0.6)
    for p in axes[0, 1].patches:
        axes[0, 1].annotate(f"{p.get_height():.2%}", (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='center', xytext=(0, 7), textcoords='offset points', fontweight='bold')
        
    # Churn by Tech Support
    tech_rates = df_eda.groupby("TechSupport")["Churn_Binary"].mean().reset_index()
    sns.barplot(data=tech_rates, x="TechSupport", y="Churn_Binary", hue="TechSupport", ax=axes[1, 0], palette="Purples", legend=False)
    axes[1, 0].set_title("Churn Rate by Tech Support Availability")
    axes[1, 0].set_ylabel("Churn Probability P(y=1)")
    axes[1, 0].set_ylim(0, 0.6)
    for p in axes[1, 0].patches:
        axes[1, 0].annotate(f"{p.get_height():.2%}", (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='center', xytext=(0, 7), textcoords='offset points', fontweight='bold')
        
    # Churn by Tenure Cohort
    df_eda["Tenure_Group"] = pd.cut(
        df_eda["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["<6 mos", "6-12 mos", "12-24 mos", "24-48 mos", ">48 mos"]
    )
    tenure_rates = df_eda.groupby("Tenure_Group", observed=False)["Churn_Binary"].mean().reset_index()
    sns.barplot(data=tenure_rates, x="Tenure_Group", y="Churn_Binary", hue="Tenure_Group", ax=axes[1, 1], palette="Oranges", legend=False)
    axes[1, 1].set_title("Churn Rate by Tenure Cohort")
    axes[1, 1].set_ylabel("Churn Probability P(y=1)")
    axes[1, 1].set_ylim(0, 0.6)
    for p in axes[1, 1].patches:
        axes[1, 1].annotate(f"{p.get_height():.2%}", (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='center', xytext=(0, 7), textcoords='offset points', fontweight='bold')
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(os.path.join(output_dir, "eda_bivariate_churn_rates.png"), dpi=300)
    plt.close(fig)
    
    # Figure 3: Correlation Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn_Binary"]
    corr = df_eda[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".3f", ax=ax, cbar_kws={"label": "Pearson Correlation"})
    ax.set_title("Numerical Features Correlation Matrix (Collinearity & Target)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "eda_correlation_matrix.png"), dpi=300)
    plt.close(fig)


def run_eda(df: pd.DataFrame, output_dir: str = "reports/figures") -> Dict[str, Any]:
    """Execute complete EDA pipeline and persist summary JSON and figures."""
    summary = compute_eda_summary(df)
    generate_eda_figures(df, output_dir)
    
    reports_dir = os.path.dirname(output_dir) if output_dir.endswith("figures") else output_dir
    os.makedirs(reports_dir, exist_ok=True)
    summary_path = os.path.join(reports_dir, "eda_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    return summary


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_loader import load_raw_data, clean_and_prepare_data
    print("Loading data for EDA...")
    raw = load_raw_data()
    cleaned, _ = clean_and_prepare_data(raw)
    print("Generating EDA summary and figures...")
    eda_stats = run_eda(cleaned)
    print("EDA completed successfully! Figures saved to reports/figures/ and summary saved to reports/eda_summary.json.")

